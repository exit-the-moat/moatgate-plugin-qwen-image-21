# SPDX-License-Identifier: Apache-2.0
# img21: the Qwen-Image 2.1 VAE decoder (diffusers AutoencoderKLQwenImage21, single image) on one p150a with ttnn.
# For one frame the "causal 3D" decoder is a plain 2D conv net: conv_in, mid (res, single-head attention, res), five
# residual up blocks (3 res blocks each; four of them upsample 2x with nearest-exact + 3x3 conv, plus the DupUp
# shortcut = channel repeat + pixel shuffle of the block input), RMS norm + SiLU + conv_out, clamp to [-1, 1].
# The upsample3d time_conv and the temporal half of DupUp are skipped exactly as diffusers does for the first chunk.
# Activations NHWC, flattened [1, 1, H*W, C] between ops.
import math, time
import torch
import ttnn
from models.tt_dit.layers.conv2d import Conv2d


PADC = __import__("os").environ.get("QI21_VAE_PADC", "1") == "1"
_pc = lambda c: (-(-c // 32) * 32) if PADC else c   # channel counts padded to whole tiles (144 -> 160); exact: zero weights


def _c(dev, conv, k, pad):
    ci, co = conv.in_channels, conv.out_channels
    w = conv.weight.detach().float(); b = conv.bias.detach().float()
    if _pc(ci) != ci or _pc(co) != co:
        w2 = torch.zeros(_pc(co), _pc(ci), *w.shape[2:]); w2[:co, :ci] = w; w = w2
        b2 = torch.zeros(_pc(co)); b2[:co] = b; b = b2
    m = Conv2d(_pc(ci), _pc(co), kernel_size=k, padding=pad, mesh_device=dev)
    m.load_torch_state_dict({"weight": w, "bias": b})
    m.real_out = co
    return m


class _Slices:
    """Conv2d DRAM width-slice count: tt_dit's default for unknown shapes is ceil(w / 32) (60 slices at 1920 px);
    QI21_VAE_SLICE_DIV divides it (fewer, larger slices) and convs below QI21_VAE_NOSLICE pixels run unsliced."""
    def __init__(self, div, noslice):
        self.div, self.noslice = div, noslice

    def get(self, key, default):
        h, w = key[0], key[1]
        if h * w <= self.noslice:
            return 1
        return max(1, math.ceil(default / self.div))


class VaeDecTT:
    def __init__(self, dev, vae, act_dtype=ttnn.bfloat16, slice_div=2, noslice=0, fid="HiFi4"):
        self.dev = dev
        Conv2d.slice_default = _Slices(slice_div, noslice)
        Conv2d.compute_config = ttnn.WormholeComputeKernelConfig(math_fidelity=getattr(ttnn.MathFidelity, fid), math_approx_mode=False,
                                                                fp32_dest_acc_en=True, packer_l1_acc=False)
        self.dbg_info = None; self.silu_copy = True
        d = vae.decoder
        self.cc = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                                         fp32_dest_acc_en=True, packer_l1_acc=False)
        self.pq = _c(dev, vae.post_quant_conv, 1, 0)
        self.conv_in = _c(dev, d.conv_in, 3, 1)
        self.mid = [self._res(d.mid_block.resnets[0]), self._attn(d.mid_block.attentions[0]), self._res(d.mid_block.resnets[1])]
        self.ups = []
        for ub in d.up_blocks:
            e = dict(res=[self._res(r) for r in ub.resnets], up=None, dup=None)
            if ub.upsampler is not None:
                e["up"] = _c(dev, ub.upsampler.resample[1], 3, 1)
            if ub.avg_shortcut is not None:
                s = ub.avg_shortcut
                e["dup"] = (s.in_channels, s.out_channels, s.repeats, s.factor_t, s.factor_s)
            self.ups.append(e)
        self.norm_out = self._norm(d.norm_out)
        self.conv_out = _c(dev, d.conv_out, 3, 1)

    def _norm(self, n):
        # F.normalize(x) * sqrt(C) * gamma == x / rms(x) * gamma, i.e. ttnn.rms_norm with weight gamma.
        # Padded channels (zeros) enlarge the mean's divisor: scale gamma by sqrt(C / C_pad), padded gamma = 0.
        g = n.gamma.detach().float().flatten()
        C = g.shape[0]; Cp = _pc(C)
        if Cp != C:
            g2 = torch.zeros(Cp); g2[:C] = g * math.sqrt(C / Cp); g = g2
        g = g.reshape(1, -1)
        return dict(C=C, w=ttnn.from_torch(g.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev))

    def _res(self, r):
        e = dict(n1=self._norm(r.norm1), c1=_c(self.dev, r.conv1, 3, 1), n2=self._norm(r.norm2), c2=_c(self.dev, r.conv2, 3, 1), sc=None)
        if not isinstance(r.conv_shortcut, torch.nn.Identity):
            e["sc"] = _c(self.dev, r.conv_shortcut, 1, 0)
        return e

    def _attn(self, a):
        return dict(attn=True, n=self._norm(a.norm), qkv=_c(self.dev, a.to_qkv, 1, 0), proj=_c(self.dev, a.proj, 1, 0))

    # ------------------------------------------------------------------ ops on flattened [1, 1, H*W, C] (h, w carried)
    def tile(self, x):
        return x if x.layout == ttnn.TILE_LAYOUT else ttnn.to_layout(x, ttnn.TILE_LAYOUT)

    def rms(self, x, n, silu=True):
        y = ttnn.rms_norm(self.tile(x), epsilon=1e-12, weight=n["w"], compute_kernel_config=self.cc)
        if silu:
            y = ttnn.silu(y)
        return y

    def conv(self, m, x, h, w):
        """ttnn.conv2d on flattened [1, 1, H*W, C]; knobs: QI21_VAE_ABH (act_block_h), QI21_VAE_DB (double buffers),
        QI21_VAE_CFGDRAM (config tensors in DRAM for > 1M px; 1 = tt_dit default)."""
        E = __import__("os").environ
        if x.layout != ttnn.ROW_MAJOR_LAYOUT:
            x = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
        big = h * w > 1024 * 1024
        ns = Conv2d.slice_default.get((h, w, m.in_channels, m.out_channels), max(1, math.ceil(w / 32)))
        abh = int(E.get("QI21_VAE_ABH_BIG", "64") if big else E.get("QI21_VAE_ABH", "32"))
        db = E.get("QI21_VAE_DB", "1") == "1"
        cc = ttnn.Conv2dConfig(act_block_h_override=abh, config_tensors_in_dram=(big and E.get("QI21_VAE_CFGDRAM", "1") == "1") or getattr(self, "cfg_dram_all", False),
                               enable_act_double_buffer=db, enable_weights_double_buffer=db)
        # img21: prepared (device-layout) weights depend on the input shape and slicing: cache them per (h, w)
        if not hasattr(m, "_prep"): m._prep = {}
        pw, pb = m._prep.get((h, w), (None, None))
        y, (ho, wo), (pw, pb) = ttnn.conv2d(
            input_tensor=x, weight_tensor=pw or m.weight.data, bias_tensor=pb or m.bias.data,
            in_channels=m.in_channels, out_channels=m.out_channels, device=self.dev, kernel_size=m.kernel_size, stride=(1, 1),
            padding=m.padding, batch_size=1, input_height=h, input_width=w, conv_config=cc, compute_config=Conv2d.compute_config,
            slice_config=ttnn.Conv2dSliceConfig(num_slices=ns, slice_type=ttnn.Conv2dDRAMSliceWidth) if ns > 1 else None,
            return_output_dim=True, return_weights_and_bias=True)
        m._prep[(h, w)] = (pw, pb)
        return ttnn.reshape(y, (1, 1, ho * wo, m.out_channels))

    def resblock(self, e, x, h, w):
        sc = self.conv(e["sc"], x, h, w) if e["sc"] is not None else x
        T = getattr(self, "timing", None)
        def tick(k):
            if T is not None:
                ttnn.synchronize_device(self.dev); now = time.time(); T[k] = T.get(k, 0) + now - T["_t"]; T["_t"] = now
        if T is not None: T["_t"] = time.time()
        dbg = getattr(self, "dbg", None) if e is self.mid[0] else None
        g = (lambda k, t: dbg.__setitem__(k, ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float().reshape(1, h, w, -1).permute(0, 3, 1, 2))) if dbg is not None else (lambda *a: None)
        y = self.rms(x, e["n1"], silu=False); g("r_n1", y); y = ttnn.silu(y); g("r_s1", y)
        if dbg is not None:
            yr = ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT); g("r_s1rm", yr)
        y2 = self.conv(e["c1"], y, h, w); ttnn.deallocate(y); g("r_c1", y2)
        y = self.rms(y2, e["n2"]); ttnn.deallocate(y2)
        y2 = self.conv(e["c2"], y, h, w); ttnn.deallocate(y)
        out = ttnn.add(self.tile(y2), self.tile(sc)); ttnn.deallocate(y2)
        if e["sc"] is not None: ttnn.deallocate(sc)
        return out

    def attnblock(self, e, x, h, w):
        c = e["n"]["C"]
        y = self.rms(x, e["n"], silu=False)
        qkv = self.tile(self.conv(e["qkv"], y, h, w)); ttnn.deallocate(y)
        q = ttnn.slice(qkv, [0, 0, 0, 0], [1, 1, h * w, c]); k = ttnn.slice(qkv, [0, 0, 0, c], [1, 1, h * w, 2 * c])
        v = ttnn.slice(qkv, [0, 0, 0, 2 * c], [1, 1, h * w, 3 * c]); ttnn.deallocate(qkv)
        # single head of width C (1152): plain matmul attention (scores 8160 x 8160 in DRAM, softmax in fp32 accumulate)
        sc = ttnn.matmul(q, k, transpose_b=True, compute_kernel_config=self.cc)
        sc = ttnn.multiply(sc, 1.0 / math.sqrt(c))
        pr = ttnn.softmax(sc, dim=-1, numeric_stable=True); ttnn.deallocate(sc)
        o = ttnn.matmul(pr, v, compute_kernel_config=self.cc); ttnn.deallocate(pr)
        for t_ in (q, k, v): ttnn.deallocate(t_)
        o2 = self.conv(e["proj"], o, h, w); ttnn.deallocate(o)
        return ttnn.add(self.tile(o2), self.tile(x))

    def dupup(self, spec, x, h, w):
        """DupUp3D for the first chunk: out[o, 2h+i, 2w+j] = x[(((o*ft + ft-1)*fs + i)*fs + j) // repeats]."""
        cin, cout, rep, ft, fs = spec
        if not hasattr(self, "_sel"): self._sel = {}
        key = (cin, cout)
        if key not in self._sel:
            S = torch.zeros(cin, fs * fs * cout)
            for i in range(fs):
                for j in range(fs):
                    for o in range(cout):
                        S[(((o * ft + ft - 1) * fs + i) * fs + j) // rep, (i * fs + j) * cout + o] = 1
            self._sel[key] = ttnn.from_torch(S.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)
        y = ttnn.matmul(self.tile(x), self._sel[key], compute_kernel_config=self.cc)   # exact selection
        y = ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT)
        y = ttnn.reshape(y, (h, w, fs, fs * cout))
        y = ttnn.permute(y, (0, 2, 1, 3))
        return ttnn.reshape(y, (1, 1, h * fs * w * fs, cout))

    def upsample(self, m, x, h, w):
        c = m.in_channels
        x = ttnn.reshape(ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT), (1, h, w, c))
        y = ttnn.upsample(x, scale_factor=2, mode="nearest")
        y = ttnn.reshape(y, (1, 1, 4 * h * w, c))
        return self.conv(m, y, 2 * h, 2 * w)

    def __call__(self, z):
        """z: torch [1, 64, H/16, W/16] (already de-normalised). Returns torch [1, C, H, W] in [-1, 1] (fp32)."""
        b, c, h, w = z.shape
        x = ttnn.from_torch(z.permute(0, 2, 3, 1).reshape(1, 1, h * w, c).to(torch.bfloat16).contiguous(), dtype=ttnn.bfloat16,
                            layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev)
        T = getattr(self, "timing", None)
        def tick(k):
            if T is not None:
                ttnn.synchronize_device(self.dev); now = time.time(); T[k] = T.get(k, 0) + now - T["_t"]; T["_t"] = now
        if T is not None: T["_t"] = time.time()
        dbg = getattr(self, "dbg", None)
        grab = (lambda k, t, hh, ww: dbg.__setitem__(k, ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float().reshape(1, hh, ww, -1).permute(0, 3, 1, 2))) if dbg is not None else (lambda *a: None)
        x = self.conv(self.pq, x, h, w); grab("pq", x, h, w)
        x = self.conv(self.conv_in, x, h, w); grab("conv_in", x, h, w); tick("in")
        for j, e in enumerate(self.mid):
            x = self.attnblock(e, x, h, w) if e.get("attn") else self.resblock(e, x, h, w)
            grab(f"mid{j}", x, h, w); tick("mid")
        for ui, e in enumerate(self.ups):
            x0 = x
            for r in e["res"]:
                x = self.resblock(r, x, h, w)
            tick(f"up{ui}_res")
            if e["up"] is not None:
                x = self.upsample(e["up"], x, h, w); tick(f"up{ui}_upsample")
            if e["dup"] is not None:
                s = self.dupup(e["dup"], x0, h, w)
                x = ttnn.add(self.tile(x), self.tile(s)); ttnn.deallocate(s); tick(f"up{ui}_dup")
            if e["up"] is not None:
                h, w = 2 * h, 2 * w
            grab(f"up{ui}", x, h, w)
        x = self.rms(x, self.norm_out)
        x = self.conv(self.conv_out, x, h, w)
        x = ttnn.clamp(self.tile(x), -1.0, 1.0); tick("head")
        cc = self.conv_out.real_out
        out = ttnn.to_torch(ttnn.get_device_tensors(x)[0]).float().reshape(1, h, w, -1)[..., :cc].permute(0, 3, 1, 2); tick("readback")
        return out
