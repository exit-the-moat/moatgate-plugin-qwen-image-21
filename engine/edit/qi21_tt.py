# SPDX-License-Identifier: Apache-2.0
# img21: Qwen-Image 2.1 denoising transformer (QwenImage21Transformer2DModel, 7.1B single-stream DiT) on ONE Tenstorrent
# p150a with ttnn. Written for the Exit the Moat port (2026-11-29); math follows diffusers' transformer_qwenimage21.py
# (Apache-2.0) and is checked against it on the CPU (ref_dit.py / pcc_dit.py).
#
# Structure (T2I, causal_condition=True, prefix KV cache = the diffusers default use_kv_cache=True):
#   * prefix pass, once per prompt: the text tokens run through all 32 blocks with the t=0 modulation and causal
#     attention; each block keeps the text K/V (after q/k RMSNorm + RoPE).
#   * image pass, once per denoising step: only the target-image tokens run; their attention is full attention over
#     [image ; cached text]. Step 0 of diffusers is the joint "extract" forward, which computes exactly this split.
#   * modulation (shared over blocks) depends on the timestep only: computed on the host in fp32 for every schedule
#     timestep once per process (EP3-style modulation cache), uploaded as rows.
# Levers are switches in Cfg (one per lever, default = the first correct version).
import math, os, time
from dataclasses import dataclass, field

import torch
import ttnn
from safetensors.torch import load_file

from models.tt_dit.utils.matmul import get_matmul_config
from models.tt_dit.utils.mochi import get_rot_transformation_mat
from models.tt_dit.utils.tensor import prepare_for_fused_swiglu

DIM, HEADS, HD, MLP, NB = 4096, 32, 128, 12288, 32
EPS = 1e-6


def _fid(name):
    return getattr(ttnn.MathFidelity, name)


@dataclass
class Cfg:
    wdtype: str = "bf8"          # block linear weights: bf16 / bf8 / bf4
    mm_fid: str = "HiFi2"        # block matmul fidelity
    act8: bool = False           # 8-bit activations into the block matmuls (minimal_matmul needs equal dtypes)
    mm: str = "linear"           # linear (ttnn.linear) / minimal (ttnn.experimental.minimal_matmul)
    swiglu_fused: bool = False   # minimal_matmul fuse_swiglu for gate/proj
    sdpa_fid: str = "HiFi2"
    sdpa_q: int = 256
    sdpa_k: int = 512
    sdpa_exp_approx: bool = False
    sdpa_math_approx: bool = False
    att8: bool = False           # q/k/v in BF8 into SDPA (after RoPE)
    attout8: bool = False        # SDPA output in BF8 into to_out
    norm_fid: str = "HiFi4"
    rope_fid: str = "HiFi4"
    fp32_acc: bool = True
    mm_blocks: dict = field(default_factory=dict)   # (M,K,N) -> (mb,kb,nb,sh,sw)
    fuse_qk: bool = False        # q/k per-head RMSNorm + RoPE (+ head split) in one op (tt_dit dit_fused_distributed_rmsnorm)
    qkv_split: bool = False      # qkv matmul writes q / k / v as three tensors (minimal_matmul_split)
    ln_fused: bool = False       # modulated LayerNorm as tt_dit's fused Welford op, output straight in the matmul dtype
    mm_tuned: bool = False       # blockings from the mmbench sweep (11x10 grid, BF8, HiFi2) instead of the 8x8x8 default
    fuse_res: bool = False       # to_out / ff2 as dit_minimal_matmul_addcmul_fused: x + gate * (h @ W) in the matmul epilogue
    kvbuf: bool = False          # img21 edit: K/V buffers [image slot | cached prefix] built once per prompt; per step fill_cache writes the image K/V in place
    pfx_nomask: bool = False     # img21 edit: prefix chunks inside one image block run unmasked (logical key length = block end)
    kv8: bool = False            # q/k (fused norm output) and v in BF8 before the K/V concat; prefix K/V kept in BF8


# mmbench_HiFi2.json (29 Nov, card 1): best (M_block, K_block, N_block, sub_h, sub_w) per DiT shape on the 11x10 grid
MM_TUNED = {(8160, 4096, 24576): (4, 16, 8, 4, 1), (8160, 12288, 4096): (8, 8, 8, 4, 1), (8160, 4096, 12288): (4, 16, 4, 4, 1),
            (8160, 4096, 4096): (8, 8, 8, 4, 1)}


# mmbench_LoFi.json (29 Nov, card 1): the same sweep at LoFi
MM_TUNED_LOFI = {(8160, 4096, 24576): (16, 8, 8, 1, 4), (8160, 12288, 4096): (8, 8, 8, 4, 1), (8160, 4096, 12288): (4, 16, 16, 1, 4),
                 (8160, 4096, 4096): (8, 4, 8, 4, 1)}


def open_dev():
    """1x1 mesh device (tt_dit's fused ops need a MeshDevice); TT_VISIBLE_DEVICES picks the card."""
    return ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=32768, trace_region_size=200_000_000)


def to_t(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]) if hasattr(ttnn, "get_device_tensors") else ttnn.to_torch(t)


class QI21:
    def __init__(self, dev, mdir, cfg: Cfg, cache_dir=None, log=print):
        self.dev, self.cfg, self.log = dev, cfg, log
        self.cache_dir = cache_dir or os.environ.get("QI21_CACHE", "/mnt/nvme/qi21/cache")
        os.makedirs(self.cache_dir, exist_ok=True)
        t0 = time.time()
        self.sd_files = mdir + "/transformer"
        self._sd = None
        self.grid = dev.compute_with_storage_grid_size()
        wdt = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b}[cfg.wdtype]
        self.wdt = wdt
        self.blocks = []
        for i in range(NB):
            p = f"transformer_blocks.{i}."
            qkv = lambda: torch.cat([self.sd(p + "attn.to_q.weight"), self.sd(p + "attn.to_k.weight"), self.sd(p + "attn.to_v.weight")], 0).T
            if cfg.swiglu_fused:
                ff1 = lambda: prepare_for_fused_swiglu(torch.cat([self.sd(p + "img_mlp.gate_layer.weight"), self.sd(p + "img_mlp.proj.weight")], 0).T,
                                                       ndev=1, gate_is_first=True)
                b = dict(ff1=self.w(f"b{i}_ff1_sw", ff1, wdt))
            else:
                b = dict(gate=self.w(f"b{i}_gate", lambda: self.sd(p + "img_mlp.gate_layer.weight").T, wdt),
                         proj=self.w(f"b{i}_proj", lambda: self.sd(p + "img_mlp.proj.weight").T, wdt))
            b.update(qkv=self.w(f"b{i}_qkv", qkv, wdt),
                     o=self.w(f"b{i}_o", lambda: self.sd(p + "attn.to_out.0.weight").T, ttnn.bfloat16 if cfg.fuse_res else wdt),
                     ff2=self.w(f"b{i}_ff2", lambda: self.sd(p + "img_mlp.out.weight").T, ttnn.bfloat16 if cfg.fuse_res else wdt),
                     nq=self.w(f"b{i}_nq", lambda: self.sd(p + "attn.norm_q.weight").reshape(1, HD), ttnn.bfloat16),
                     nk=self.w(f"b{i}_nk", lambda: self.sd(p + "attn.norm_k.weight").reshape(1, HD), ttnn.bfloat16))
            self.blocks.append(b)
        bf = ttnn.bfloat16
        if cfg.fuse_qk:
            from models.tt_dit.layers.normalization import DistributedRMSNorm
            from models.tt_dit.parallel.manager import CCLManager
            self.ccl = CCLManager(dev, num_links=1, topology=ttnn.Topology.Linear)
            for i, b in enumerate(self.blocks):
                for nm in ("q", "k"):
                    n = DistributedRMSNorm(embedding_dim=DIM, norm_eps=EPS, norm_elementwise_affine=True, bias=False, mesh_axis=0,
                                           mesh_device=dev, ccl_manager=self.ccl)
                    n.load_torch_state_dict({"weight": to_t(b["n" + nm]).reshape(HD).float().repeat(HEADS).to(torch.bfloat16)})
                    b["fn" + nm] = n
        if cfg.ln_fused:
            from models.tt_dit.layers.normalization import DistributedLayerNorm
            from models.tt_dit.parallel.manager import CCLManager
            if not hasattr(self, "ccl"):
                self.ccl = CCLManager(dev, num_links=1, topology=ttnn.Topology.Linear)
            self.ln = DistributedLayerNorm(DIM, norm_eps=EPS, norm_elementwise_affine=False, bias=False, mesh_axis=0, mesh_device=dev,
                                           ccl_manager=self.ccl)
            self.zero_row = ttnn.from_torch(torch.zeros(1, DIM, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        self.img_in = self.w("img_in", lambda: self.sd("img_in.weight").T, bf)
        self.proj_out = self.w("proj_out", lambda: self.sd("proj_out.weight").T, bf)
        self.txt_in1 = self.w("txt_in1", lambda: self.sd("txt_in.in_layer.weight").T, bf)
        self.txt_in2 = self.w("txt_in2", lambda: self.sd("txt_in.out_layer.weight").T, bf)
        self.txt_norm = self.w("txt_norm", lambda: (self.sd("txt_in.text_norm.weight").float() + 1).reshape(1, DIM), bf)
        # host-side (fp32) timestep tower + shared modulation + final-norm scale
        self.t_l1 = self.sd("time_text_embed.timestep_embedder.linear_1.weight").float()
        self.t_l2 = self.sd("time_text_embed.timestep_embedder.linear_2.weight").float()
        self.mod_w = self.sd("modulation.1.weight").float()
        self.out_w = self.sd("norm_out.linear.weight").float()
        self._sd = None
        self.tm = ttnn.from_torch(get_rot_transformation_mat(), dtype=bf, layout=ttnn.TILE_LAYOUT, device=dev)
        self.mod_cache = {}
        c = cfg
        self.cc_mm = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=_fid(c.mm_fid), math_approx_mode=False,
                                                            fp32_dest_acc_en=c.fp32_acc, packer_l1_acc=True)
        self.cc_hi = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                                            fp32_dest_acc_en=True, packer_l1_acc=True)
        self.cc_norm = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=_fid(c.norm_fid), math_approx_mode=False,
                                                              fp32_dest_acc_en=True, packer_l1_acc=False)
        self.cc_rope = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=_fid(c.rope_fid), math_approx_mode=False,
                                                              fp32_dest_acc_en=True, packer_l1_acc=True)
        self.cc_sdpa = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=_fid(c.sdpa_fid), math_approx_mode=c.sdpa_math_approx,
                                                              fp32_dest_acc_en=False, packer_l1_acc=False)
        self.pc_sdpa = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(self.grid.x, self.grid.y), q_chunk_size=c.sdpa_q,
                                              k_chunk_size=c.sdpa_k, exp_approx_mode=c.sdpa_exp_approx)
        self.pc_sdpa_txt = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(self.grid.x, self.grid.y), q_chunk_size=64,
                                                  k_chunk_size=64, exp_approx_mode=False)
        log(f"QI21 weights ready {time.time()-t0:.1f}s (wdtype {c.wdtype})")

    # ---------------------------------------------------------------- weights
    def sd(self, k):
        if self._sd is None:
            self._sd = {}
            for f in sorted(os.listdir(self.sd_files)):
                if f.endswith(".safetensors"):
                    self._sd.update(load_file(os.path.join(self.sd_files, f)))
        return self._sd[k]

    def w(self, name, fn, dtype):
        tag = {ttnn.bfloat16: "bf16", ttnn.bfloat8_b: "bf8", ttnn.bfloat4_b: "bf4"}[dtype]
        path = f"{self.cache_dir}/{name}_{tag}.tensorbin"
        if os.path.exists(path):
            return ttnn.load_tensor(path, device=self.dev)
        t = fn().contiguous().to(torch.bfloat16)
        h = ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT)
        ttnn.dump_tensor(path[:-10] + ".tmp.tensorbin", h)
        os.replace(path[:-10] + ".tmp.tensorbin", path)
        return ttnn.to_device(h, self.dev)

    # ---------------------------------------------------------------- host-side timestep tables
    def modrows(self, t):
        """t = scheduler timestep in [0, 1000]. Returns device rows (1+s1, tanh g1, 1+s2, tanh g2, 1+s_out)."""
        key = round(float(t), 6)
        if key not in self.mod_cache:
            half = 128
            freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
            # diffusers: timestep/1000 in bf16 (pipeline), *1000 in fp32 inside the embedding
            tt = torch.tensor([float(t)], dtype=torch.float32).to(torch.bfloat16).float() / 1000
            tt = torch.tensor([tt.item()]).to(torch.bfloat16).float() * 1000
            a = tt[:, None] * freqs[None]
            emb = torch.cat([torch.cos(a), torch.sin(a)], -1).to(torch.bfloat16).float()
            temb = (torch.nn.functional.silu((emb @ self.t_l1.T).to(torch.bfloat16).float()).to(torch.bfloat16).float() @ self.t_l2.T).to(torch.bfloat16).float()
            st = torch.nn.functional.silu(temb).to(torch.bfloat16).float()
            mod = (st @ self.mod_w.T).to(torch.bfloat16).float()
            s1, g1, s2, g2 = mod.chunk(4, -1)
            so = (st @ self.out_w.T).to(torch.bfloat16).float()
            rows = [1 + s1, torch.tanh(g1), 1 + s2, torch.tanh(g2), 1 + so]
            up = lambda r, sh: ttnn.from_torch(r.to(torch.bfloat16).reshape(*sh), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)
            # norm weights as [1, DIM] (layer_norm), gates as [1, 1, 1, DIM] (addcmul broadcast)
            self.mod_cache[key] = [up(rows[0], (1, DIM)), up(rows[1], (1, 1, 1, DIM)), up(rows[2], (1, DIM)), up(rows[3], (1, 1, 1, DIM)),
                                   up(rows[4], (1, DIM))]
        return self.mod_cache[key]

    @staticmethod
    def rope_angles(pos3):
        """pos3: [S, 3] (frame, h, w) positions -> [S, 64] angles (axes 16/56/56, theta 10000)."""
        outs = []
        for ax, d in enumerate((16, 56, 56)):
            inv = 1.0 / torch.pow(10000, torch.arange(0, d, 2).to(torch.float32).div(d))
            outs.append(torch.outer(pos3[:, ax].float(), inv))
        return torch.cat(outs, -1)

    def rope_dev(self, ang, S_pad):
        cos = torch.cos(ang).repeat_interleave(2, -1)
        sin = torch.sin(ang).repeat_interleave(2, -1)
        if cos.shape[0] < S_pad:
            z = torch.zeros(S_pad - cos.shape[0], HD)
            cos, sin = torch.cat([cos, z + 1]), torch.cat([sin, z])
        f = lambda x: ttnn.from_torch(x.reshape(1, 1, S_pad, HD).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)
        return f(cos), f(sin)

    # ---------------------------------------------------------------- ops
    def mod_ln(self, x, w):
        """LayerNorm(x) * w (w = 1 + scale row)."""
        if self.cfg.ln_fused:
            return self.ln(x, dynamic_weight=w, dynamic_bias=self.zero_row, dtype=ttnn.bfloat8_b if self.cfg.act8 else None)
        return ttnn.layer_norm(x, epsilon=EPS, weight=w, compute_kernel_config=self.cc_norm)

    def gelu_tanh(self, x):
        """0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))), as torch's GELU(approximate='tanh')."""
        x3 = ttnn.multiply(ttnn.multiply(x, x), x)
        inner = ttnn.multiply(ttnn.add(x, ttnn.multiply(x3, 0.044715)), math.sqrt(2 / math.pi))
        return ttnn.multiply(ttnn.multiply(x, 0.5), ttnn.add(ttnn.tanh(inner), 1.0))

    def mmcfg(self, M, K, N):
        tab = MM_TUNED_LOFI if self.cfg.mm_fid == "LoFi" else MM_TUNED
        blk = self.cfg.mm_blocks.get((M, K, N)) or (tab.get((M, K, N)) if self.cfg.mm_tuned else None)
        if blk is None:
            return get_matmul_config(M, K, N, self.grid)
        return ttnn.MinimalMatmulConfig(M_block_size=blk[0], K_block_size=blk[1], N_block_size=blk[2], subblock_h=blk[3], subblock_w=blk[4],
                                        compute_with_storage_grid_size=self.grid)

    def mm_res(self, x, w, res, gate):
        """res + gate * (x @ w), fused when cfg.fuse_res."""
        if not self.cfg.fuse_res:
            y = self.mm(x, w); out = ttnn.addcmul(res, y, gate); ttnn.deallocate(y); return out
        if x.get_dtype() != w.get_dtype():
            x = ttnn.typecast(x, w.get_dtype())
        M, K, N = x.padded_shape[-2], x.padded_shape[-1], w.padded_shape[-1]
        out = ttnn.experimental.dit_minimal_matmul_addcmul_fused(x, w, 1.0, res, gate, config=self.mmcfg(M, K, N),
                                                                compute_kernel_config=self.cc_mm, dtype=res.get_dtype())
        return out if len(out.shape) == 4 else ttnn.reshape(out, (1, 1, out.shape[-2], out.shape[-1]))

    def mm(self, x, w, out_dtype=None):
        c = self.cfg
        if c.mm == "minimal":
            if x.get_dtype() != w.get_dtype():
                x = ttnn.typecast(x, w.get_dtype())
            M, K, N = x.padded_shape[-2], x.padded_shape[-1], w.padded_shape[-1]
            cfg = self.mmcfg(M, K, N)
            return ttnn.experimental.minimal_matmul(input_tensor=x, weight_tensor=w, config=cfg, compute_kernel_config=self.cc_mm,
                                                    dtype=out_dtype or ttnn.bfloat16)
        if c.act8 and x.get_dtype() != ttnn.bfloat8_b:
            x = ttnn.typecast(x, ttnn.bfloat8_b)
        return ttnn.linear(x, w, compute_kernel_config=self.cc_mm, dtype=out_dtype or ttnn.bfloat16,
                           core_grid=ttnn.CoreGrid(y=self.grid.y, x=self.grid.x))

    def ffn(self, b, h):
        c = self.cfg
        if c.swiglu_fused:
            M, K, N = h.padded_shape[-2], h.padded_shape[-1], b["ff1"].padded_shape[-1]
            if h.get_dtype() != b["ff1"].get_dtype():
                h = ttnn.typecast(h, b["ff1"].get_dtype())
            cfg = self.mmcfg(M, K, N)
            f = ttnn.experimental.minimal_matmul(input_tensor=h, weight_tensor=b["ff1"], config=cfg, compute_kernel_config=self.cc_mm,
                                                 dtype=ttnn.bfloat8_b if (c.act8 and not c.fuse_res) else ttnn.bfloat16, fuse_swiglu=True)
        else:
            g = self.mm(h, b["gate"]); u = self.mm(h, b["proj"])
            f = ttnn.multiply(u, g, input_tensor_b_activations=[ttnn.UnaryOpType.SILU])
            ttnn.deallocate(g); ttnn.deallocate(u)
        if getattr(self, "_ffn_res", None) is not None:
            res, gate = self._ffn_res; self._ffn_res = None
            y = self.mm_res(f, b["ff2"], res, gate)
        else:
            y = self.mm(f, b["ff2"])
        ttnn.deallocate(f)
        return y

    def qkv_heads(self, b, h, cos, sin, qk_dtype=None):
        c = self.cfg
        if c.fuse_qk:
            if c.qkv_split:
                x = h if h.get_dtype() == b["qkv"].get_dtype() else ttnn.typecast(h, b["qkv"].get_dtype())
                M, K, N = x.padded_shape[-2], x.padded_shape[-1], b["qkv"].padded_shape[-1]
                q_f, k_f, v_f = ttnn.experimental.minimal_matmul_split(x, b["qkv"], chunks=3, dim=-1, compute_kernel_config=self.cc_mm,
                                                                        config=self.mmcfg(M, K, N), dtype=ttnn.bfloat16)
            else:
                qkv = self.mm(h, b["qkv"])
                q_f = ttnn.slice(qkv, [0, 0, 0, 0], [1, 1, qkv.shape[2], DIM]); k_f = ttnn.slice(qkv, [0, 0, 0, DIM], [1, 1, qkv.shape[2], 2 * DIM])
                v_f = ttnn.slice(qkv, [0, 0, 0, 2 * DIM], [1, 1, qkv.shape[2], 3 * DIM]); ttnn.deallocate(qkv)
            q = b["fnq"](q_f, num_heads_per_device=HEADS, rope_cos=cos, rope_sin=sin, trans_mat=self.tm, per_head_norm=True, dtype=qk_dtype)
            k = b["fnk"](k_f, num_heads_per_device=HEADS, rope_cos=cos, rope_sin=sin, trans_mat=self.tm, per_head_norm=True, dtype=qk_dtype)
            ttnn.deallocate(q_f); ttnn.deallocate(k_f)
            if qk_dtype is not None and v_f.get_dtype() != qk_dtype:
                v8 = ttnn.typecast(v_f, qk_dtype); ttnn.deallocate(v_f); v_f = v8
            v, _, _ = ttnn.experimental.nlp_create_qkv_heads(v_f, num_heads=HEADS, num_kv_heads=0, transpose_k_heads=False)
            ttnn.deallocate(v_f)
            return q, k, v
        qkv = self.mm(h, b["qkv"])
        q, k, v = ttnn.experimental.nlp_create_qkv_heads(qkv, num_heads=HEADS, num_kv_heads=HEADS, transpose_k_heads=False)
        ttnn.deallocate(qkv)
        q = ttnn.rms_norm(q, epsilon=EPS, weight=b["nq"], compute_kernel_config=self.cc_norm)
        k = ttnn.rms_norm(k, epsilon=EPS, weight=b["nk"], compute_kernel_config=self.cc_norm)
        q = ttnn.experimental.rotary_embedding_llama(q, cos, sin, self.tm, compute_kernel_config=self.cc_rope)
        k = ttnn.experimental.rotary_embedding_llama(k, cos, sin, self.tm, compute_kernel_config=self.cc_rope)
        return q, k, v

    # ---------------------------------------------------------------- prefix (text) pass
    def prefix(self, emb):
        """emb: torch [1, P, 4096] bf16 (Qwen3-VL hidden states). Builds the per-block text K/V cache."""
        P = emb.shape[1]; Pp = -(-P // 32) * 32
        self.P, self.Pp = P, Pp
        x = torch.zeros(1, 1, Pp, DIM, dtype=torch.bfloat16); x[0, 0, :P] = emb[0].to(torch.bfloat16)
        x = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.dev)
        # txt_in: zero-centred RMSNorm, Linear, GELU(tanh), Linear
        x = ttnn.rms_norm(x, epsilon=EPS, weight=self.txt_norm, compute_kernel_config=self.cc_hi)
        x = ttnn.linear(x, self.txt_in1, compute_kernel_config=self.cc_hi)
        x = self.gelu_tanh(x)
        x = ttnn.linear(x, self.txt_in2, compute_kernel_config=self.cc_hi)
        pos = torch.arange(P)[:, None].expand(P, 3)
        cos, sin = self.rope_dev(self.rope_angles(pos), Pp)
        s1, g1, s2, g2, _ = self.modrows(0.0)
        self.kv = []
        for b in self.blocks:
            h = ttnn.layer_norm(x, epsilon=EPS, weight=s1, compute_kernel_config=self.cc_norm)
            q, k, v = self.qkv_heads(b, h, cos, sin)
            ttnn.deallocate(h)
            o = ttnn.transformer.scaled_dot_product_attention(q, k, v, is_causal=True, program_config=self.pc_sdpa_txt,
                                                              compute_kernel_config=self.cc_hi)
            if self.cfg.kv8:
                k8, v8 = ttnn.typecast(k, ttnn.bfloat8_b), ttnn.typecast(v, ttnn.bfloat8_b); ttnn.deallocate(k); ttnn.deallocate(v); k, v = k8, v8
            self.kv.append((k, v))
            ttnn.deallocate(q)
            o = ttnn.transformer.concatenate_heads(o)
            y = self.mm(o, b["o"]); ttnn.deallocate(o)
            x = ttnn.addcmul(x, y, g1); ttnn.deallocate(y)
            h = ttnn.layer_norm(x, epsilon=EPS, weight=s2, compute_kernel_config=self.cc_norm)
            y = self.ffn(b, h); ttnn.deallocate(h)
            x = ttnn.addcmul(x, y, g2); ttnn.deallocate(y)
        ttnn.deallocate(x)

    # ---------------------------------------------------------------- joint prefix pass (text + condition images)
    def prefix_joint(self, xj, pos3, limit, C=None):
        """loa-qi21 reference images. xj: torch [S, 4096] = the joint prefix rows already projected (txt_in for text,
        img_in for condition latents, host fp32), pos3 [S, 3] RoPE positions, limit [S] exclusive key end per query
        (block-causal: text i -> i + 1, image block -> its end). Attention runs per query chunk of C rows against the
        keys [0, kend) with an additive bf4 mask (0 / -inf); the cached K/V keep the plain joint order (pads at the end
        only), so the image pass is the T2I one with a longer prefix."""
        C = C or int(os.environ.get("QI21_PCHUNK", "1024"))
        S = xj.shape[0]; Sd = -(-S // C) * C; Pp = -(-S // 32) * 32
        self.P, self.Pp = S, Pp
        tu = time.time()
        x = torch.zeros(1, 1, Sd, DIM, dtype=torch.bfloat16); x[0, 0, :S] = xj.to(torch.bfloat16)
        # upload row-major and tilize on the card (the host tilize of 33k x 4096 took up to a minute on the loaded host)
        x = ttnn.to_layout(ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.dev), ttnn.TILE_LAYOUT)
        cos, sin = self.rope_dev(self.rope_angles(pos3), Sd)
        ttnn.synchronize_device(self.dev); self.upload_s = round(time.time() - tu, 2)
        lim = torch.ones(Sd, dtype=torch.long); lim[:S] = limit
        chunks = []
        t0 = time.time()
        dev_masks = os.environ.get("QI21_DEV_MASKS", "1") == "1"
        if dev_masks and (getattr(self, "_colidx", None) is None or self._colidx_w < Sd or self._colidx_c != C):
            if getattr(self, "_colidx", None) is not None: ttnn.deallocate(self._colidx)
            ci = torch.arange(Sd, dtype=torch.float32).expand(C, Sd).reshape(1, 1, C, Sd).contiguous()
            self._colidx = ttnn.from_torch(ci, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.dev); self._colidx_w, self._colidx_c = Sd, C
        for a in range(0, Sd, C):
            la = lim[a:a + C]
            if self.cfg.pfx_nomask and a + C <= S and int(la.min()) == int(la.max()) and int(la.min()) >= a + C:
                chunks.append((a, int(la.min()), None)); continue   # all rows in one image block: keys [0, L), no mask
            kend = min(Sd, -(-int(lim[a:a + C].max()) // 512) * 512)
            if dev_masks:   # mask = (j < limit_i) - 1 -> 0 / -1, times 1e30, in bf4: built on the card (no host tilize)
                ci = self._colidx if kend == self._colidx_w else ttnn.slice(self._colidx, [0, 0, 0, 0], [1, 1, C, kend])
                lc = ttnn.from_torch(lim[a:a + C].float().reshape(1, 1, C, 1), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.dev)
                lt = ttnn.lt(ci, lc)
                mk = ttnn.typecast(ttnn.multiply(ttnn.subtract(lt, 1.0), 1e30), ttnn.bfloat4_b)
                ttnn.deallocate(lt); ttnn.deallocate(lc)
                if ci is not self._colidx: ttnn.deallocate(ci)
            else:
                m = torch.arange(kend)[None, :] < lim[a:a + C, None]
                mk = torch.zeros(1, 1, C, kend, dtype=torch.bfloat16).masked_fill_(~m[None, None], float("-inf"))
                mk = ttnn.from_torch(mk, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=self.dev)
            chunks.append((a, kend, mk))
        ttnn.synchronize_device(self.dev)
        self.mask_s = round(time.time() - t0, 2)
        qc, kc_ = (int(v) for v in os.environ.get("QI21_PSDPA", "256x256").split("x"))
        pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(self.grid.x, self.grid.y), q_chunk_size=qc, k_chunk_size=kc_,
                                    exp_approx_mode=False)
        cc = self.cc_hi if os.environ.get("QI21_PREFIX_FID", "HiFi4") == "HiFi4" else self.cc_sdpa
        qu, ku = (int(v) for v in os.environ.get("QI21_PSDPA_U", f"{qc}x{kc_}").split("x"))   # img21: chunks for the unmasked (image-block) calls
        pcu = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=(self.grid.x, self.grid.y), q_chunk_size=qu, k_chunk_size=ku, exp_approx_mode=False)
        s1, g1, s2, g2, _ = self.modrows(0.0)
        self.kv = []
        for b in self.blocks:
            h = ttnn.layer_norm(x, epsilon=EPS, weight=s1, compute_kernel_config=self.cc_norm)
            pf8 = os.environ.get("QI21_PFX8", "0") == "1"   # img21: BF8 q/k/v in the prefix SDPA (as in the steps)
            q, k, v = self.qkv_heads(b, h, cos, sin, qk_dtype=ttnn.bfloat8_b if pf8 else None)
            ttnn.deallocate(h)
            outs = []
            kvs = {}   # img21: K/V slices shared by every chunk with the same key end (one per image block)
            for a, kend, mk in chunks:
                qa = ttnn.slice(q, [0, 0, a, 0], [1, HEADS, a + C, HD])
                if mk is None:   # unmasked image-block chunk: logical key length L masks the rest
                    L = kend; Lp = -(-L // 32) * 32
                    if ("u", L) not in kvs:
                        ka = ttnn.slice(k, [0, 0, 0, 0], [1, HEADS, Lp, HD]); va = ttnn.slice(v, [0, 0, 0, 0], [1, HEADS, Lp, HD])
                        if L != Lp:
                            ka = ttnn.reshape(ka, ttnn.Shape([1, HEADS, L, HD]), ttnn.Shape([1, HEADS, Lp, HD]))
                            va = ttnn.reshape(va, ttnn.Shape([1, HEADS, L, HD]), ttnn.Shape([1, HEADS, Lp, HD]))
                        kvs[("u", L)] = (ka, va)
                    ka, va = kvs[("u", L)]
                    outs.append(ttnn.transformer.scaled_dot_product_attention(qa, ka, va, is_causal=False, program_config=pcu,
                                                                              compute_kernel_config=cc))
                    ttnn.deallocate(qa)
                    continue
                ka = k if kend == Sd else ttnn.slice(k, [0, 0, 0, 0], [1, HEADS, kend, HD])
                va = v if kend == Sd else ttnn.slice(v, [0, 0, 0, 0], [1, HEADS, kend, HD])
                outs.append(ttnn.transformer.scaled_dot_product_attention(qa, ka, va, attn_mask=mk, is_causal=False, program_config=pc,
                                                                          compute_kernel_config=cc))
                ttnn.deallocate(qa)
                if kend != Sd: ttnn.deallocate(ka); ttnn.deallocate(va)
            for ka_, va_ in kvs.values(): ttnn.deallocate(ka_); ttnn.deallocate(va_)
            o = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=2)
            if len(outs) > 1:
                for t_ in outs: ttnn.deallocate(t_)
            ttnn.deallocate(q)
            kc = k if Pp == Sd else ttnn.slice(k, [0, 0, 0, 0], [1, HEADS, Pp, HD])
            vc = v if Pp == Sd else ttnn.slice(v, [0, 0, 0, 0], [1, HEADS, Pp, HD])
            if Pp != Sd: ttnn.deallocate(k); ttnn.deallocate(v)
            if self.cfg.kv8:
                k8, v8 = ttnn.typecast(kc, ttnn.bfloat8_b), ttnn.typecast(vc, ttnn.bfloat8_b); ttnn.deallocate(kc); ttnn.deallocate(vc); kc, vc = k8, v8
            self.kv.append((kc, vc))
            o = ttnn.transformer.concatenate_heads(o)
            y = self.mm(o, b["o"]); ttnn.deallocate(o)
            x = ttnn.addcmul(x, y, g1); ttnn.deallocate(y)
            h = ttnn.layer_norm(x, epsilon=EPS, weight=s2, compute_kernel_config=self.cc_norm)
            y = self.ffn(b, h); ttnn.deallocate(h)
            x = ttnn.addcmul(x, y, g2); ttnn.deallocate(y)
            if getattr(self, "ptap", None) is not None:
                self.ptap(len(self.kv) - 1, x)
        ttnn.deallocate(x)
        for _, _, mk in chunks:
            if mk is not None: ttnn.deallocate(mk)
        ttnn.synchronize_device(self.dev); self.prefix_compute_s = round(time.time() - t0 - self.mask_s, 2)
        ttnn.deallocate(cos); ttnn.deallocate(sin)

    # ---------------------------------------------------------------- image pass (one denoising step)
    def set_image(self, lh, lw, frame=None):
        self.lh, self.lw, self.N = lh, lw, lh * lw
        fr = self.P if frame is None else frame
        hh = torch.arange(-(lh - lh // 2), lh // 2); ww = torch.arange(-(lw - lw // 2), lw // 2)
        pos = torch.stack([torch.full((lh, lw), fr), hh[:, None].expand(lh, lw), ww[None, :].expand(lh, lw)], -1).reshape(-1, 3)
        self.icos, self.isin = self.rope_dev(self.rope_angles(pos), self.N)

    def build_kvbuf(self):
        """img21 edit: per block K/V buffers [N image rows | Pp prefix rows], logical length N + P; image rows filled per step."""
        N, P, Pp = self.N, self.P, self.Pp
        dt = self.kv[0][0].get_dtype()
        z = ttnn.from_torch(torch.zeros(1, HEADS, N, HD, dtype=torch.bfloat16), dtype=dt, layout=ttnn.TILE_LAYOUT, device=self.dev)
        self.kvb = []
        for kp, vp in self.kv:
            pair = []
            for t_ in (kp, vp):
                if P != Pp:
                    t_ = ttnn.reshape(t_, ttnn.Shape([1, HEADS, Pp, HD]), ttnn.Shape([1, HEADS, Pp, HD]))
                pair.append(ttnn.concat([z, t_], dim=2))
            ttnn.deallocate(kp); ttnn.deallocate(vp)   # free each block as it is moved, so the peak is one block
            self.kvb.append(pair)
        ttnn.deallocate(z)
        self.kv = []

    def kvb_view(self, t_):
        N, P, Pp = self.N, self.P, self.Pp
        return ttnn.reshape(t_, ttnn.Shape([1, HEADS, N + P, HD]), ttnn.Shape([1, HEADS, N + Pp, HD])) if P != Pp else t_

    def kv_cat(self, k, kp):
        N, P, Pp = self.N, self.P, self.Pp
        if P != Pp:
            kp = ttnn.reshape(kp, ttnn.Shape([1, HEADS, Pp, HD]), ttnn.Shape([1, HEADS, Pp, HD]))
        c = ttnn.concat([k, kp], dim=2)
        return ttnn.reshape(c, ttnn.Shape([1, HEADS, N + P, HD]), ttnn.Shape([1, HEADS, N + Pp, HD])) if P != Pp else c

    def step(self, lat_dev, t, rows=None):
        """lat_dev: ttnn [1,1,N,64] bf16 latents. Returns the velocity prediction [1,1,N,64] (bf16, on device)."""
        c = self.cfg
        s1, g1, s2, g2, so = rows if rows is not None else self.modrows(t)
        x = ttnn.linear(lat_dev, self.img_in, compute_kernel_config=self.cc_hi)
        for i, b in enumerate(self.blocks):
            h = self.mod_ln(x, s1)
            q, k, v = self.qkv_heads(b, h, self.icos, self.isin, qk_dtype=ttnn.bfloat8_b if c.kv8 else None)
            ttnn.deallocate(h)
            if c.kvbuf and getattr(self, "kvb", None):
                KB, VB = self.kvb[i]
                ttnn.fill_cache(KB, k, 0); ttnn.fill_cache(VB, v, 0)
                ttnn.deallocate(k); ttnn.deallocate(v)
                K, V = self.kvb_view(KB), self.kvb_view(VB)
            else:
                kp, vp = self.kv[i]
                K = self.kv_cat(k, kp); V = self.kv_cat(v, vp)
                ttnn.deallocate(k); ttnn.deallocate(v)
            if c.att8 and not c.kv8:
                q, K, V = (ttnn.typecast(t_, ttnn.bfloat8_b) for t_ in (q, K, V))
            o = ttnn.transformer.scaled_dot_product_attention(q, K, V, is_causal=False, program_config=self.pc_sdpa,
                                                              compute_kernel_config=self.cc_sdpa)
            ttnn.deallocate(q)
            if not (c.kvbuf and getattr(self, "kvb", None)):
                ttnn.deallocate(K); ttnn.deallocate(V)
            o2 = ttnn.transformer.concatenate_heads(o); ttnn.deallocate(o)
            if c.attout8:
                o2 = ttnn.typecast(o2, ttnn.bfloat8_b)
            x2 = self.mm_res(o2, b["o"], x, g1); ttnn.deallocate(o2); ttnn.deallocate(x); x = x2
            h = self.mod_ln(x, s2)
            self._ffn_res = (x, g2)
            x2 = self.ffn(b, h); ttnn.deallocate(h); ttnn.deallocate(x); x = x2
            if getattr(self, "tap", None) is not None:
                self.tap(i, x)
        h = ttnn.layer_norm(x, epsilon=EPS, weight=so, compute_kernel_config=self.cc_norm)
        ttnn.deallocate(x)
        v = ttnn.linear(h, self.proj_out, compute_kernel_config=self.cc_hi)
        ttnn.deallocate(h)
        return v


class Sampler:
    """The 40-step Euler loop, optionally as one traced step (QI21 model + Euler update) replayed per timestep.
    Everything a replay reads is allocated before its capture: the latent buffer, the five modulation rows and the
    step size (copied in from per-timestep tables precomputed at set_schedule), the prefix K/V and the RoPE tables of
    the current prompt. The trace is re-captured when the prompt changes (new prefix buffers / length)."""

    def __init__(self, m: QI21, traced=True):
        self.m, self.dev, self.traced = m, m.dev, traced
        self.tid = None; self.sched = None; self.compiled = set()

    def set_schedule(self, timesteps, sigmas, N):
        m, dev = self.m, self.dev
        key = (tuple(round(float(t), 4) for t in timesteps), N)
        if self.sched == key:
            return
        self.release()
        self.rows = [m.modrows(float(t)) for t in timesteps]
        self.dts = [ttnn.from_torch(torch.full((1, 1, 1, 64), float(sigmas[i + 1] - sigmas[i]), dtype=torch.float32), dtype=ttnn.float32,
                                    layout=ttnn.TILE_LAYOUT, device=dev) for i in range(len(timesteps))]
        self.cur = [ttnn.clone(r) for r in self.rows[0]]
        self.dtcur = ttnn.clone(self.dts[0])
        self.lat = ttnn.from_torch(torch.zeros(1, 1, N, 64, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        self.sched = key

    def release(self):
        if self.tid is not None:
            ttnn.release_trace(self.dev, self.tid); self.tid = None

    def _body(self):
        m = self.m
        v = m.step(self.lat, None, rows=self.cur)
        lf = ttnn.typecast(self.lat, ttnn.float32); vf = ttnn.typecast(v, ttnn.float32); ttnn.deallocate(v)
        upd = ttnn.add(lf, ttnn.multiply(vf, self.dtcur)); ttnn.deallocate(lf); ttnn.deallocate(vf)
        new = ttnn.typecast(upd, ttnn.bfloat16); ttnn.deallocate(upd)
        ttnn.copy(new, self.lat); ttnn.deallocate(new)

    def _load(self, i):
        for d, s_ in zip(self.cur, self.rows[i]):
            ttnn.copy(s_, d)
        ttnn.copy(self.dts[i], self.dtcur)

    def run(self, noise, emb, lh, lw, step_cb=None, joint=None):
        """noise: torch [1, N, 64] bf16; emb: torch [1, P, 4096]. Returns final latents (torch [1, N, 64] bf16) and timings."""
        m, dev = self.m, self.dev
        self.release()
        if getattr(m, "kv", None):
            for k_, v_ in m.kv: ttnn.deallocate(k_); ttnn.deallocate(v_)
            m.kv = []
        for pr in getattr(m, "kvb", None) or []:
            for t_ in pr: ttnn.deallocate(t_)
        m.kvb = None
        for a in ("icos", "isin"):
            if getattr(m, a, None) is not None: ttnn.deallocate(getattr(m, a))
        t0 = time.time()
        if joint is not None:   # loa-qi21: text + condition images (refs_tt.joint_layout + host projections)
            m.prefix_joint(joint["xj"], joint["pos3"], joint["limit"]); m.set_image(lh, lw, frame=joint["frame"])
        else:
            m.prefix(emb); m.set_image(lh, lw)
        if m.cfg.kvbuf:
            m.build_kvbuf()
        tmp = ttnn.from_torch(noise.reshape(1, 1, -1, 64).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        ttnn.copy(tmp, self.lat); ttnn.deallocate(tmp)
        ttnn.synchronize_device(dev); tpre = time.time() - t0
        n = len(self.rows); st = []
        t1 = time.time()
        if self.traced:
            key = (m.P, m.N)
            if key not in self.compiled:   # programs of this prompt length compile in an eager step on a scratch copy
                keep = ttnn.clone(self.lat); self._load(0); self._body(); ttnn.copy(keep, self.lat); ttnn.deallocate(keep)
                ttnn.synchronize_device(dev); self.compiled.add(key)
            self._load(0)
            self.tid = ttnn.begin_trace_capture(dev, cq_id=0); self._body(); ttnn.end_trace_capture(dev, self.tid, cq_id=0)
            ttnn.synchronize_device(dev)
            tcap = time.time() - t1; t1 = time.time()
            for i in range(n):
                self._load(i)
                ttnn.execute_trace(dev, self.tid, cq_id=0, blocking=False)
                if step_cb: step_cb(i)
        else:
            tcap = 0.0
            for i in range(n):
                self._load(i); self._body()
                if step_cb: step_cb(i)
        ttnn.synchronize_device(dev); tden = time.time() - t1
        out = to_t(self.lat)[0, 0].reshape(1, -1, 64).to(torch.bfloat16)
        return out, dict(prefix_s=round(tpre, 3), capture_s=round(tcap, 3), denoise_s=round(tden, 4), s_per_step=round(tden / n, 4), steps=n)
