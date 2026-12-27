"""Persistent OpenAI-compatible HTTP server for Qwen-Image 2.1 (Gen / Edit / Turbo) on one Tenstorrent p150a."""

from __future__ import annotations

import base64
import io
import json
import os
import queue
import signal
import sys
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, os.environ.get("QI21_CODE_DIR", str(Path(__file__).resolve().parent.parent / "engine" / "edit")))

import numpy as np
import torch
import ttnn
from diffusers import FlowMatchEulerDiscreteScheduler
from PIL import Image

from enc_tt import EncTT
from ext.autoencoder_kl_qwenimage21 import AutoencoderKLQwenImage21
from qi21_tt import QI21, Cfg, Sampler, open_dev
from refs_tt import HostProj, RefPrep, encode_refs
from vae_tt import VaeDecTT

MDIR = os.environ.get("QI21_MODEL_DIR", "/models/qwen-image-2.1")
HOST = os.environ.get("SERVE_HOST", "127.0.0.1")
PORT = int(os.environ.get("SERVE_PORT", "8091"))
DEFAULT_MODE = os.environ.get("QI21_MODE", "gen")  # gen | edit | turbo
DEFAULT_FID = os.environ.get("QI21_MATMUL_FID", "LoFi")

F_BASE = dict(
    mm="minimal",
    swiglu_fused=True,
    act8=True,
    fuse_qk=True,
    qkv_split=True,
    att8=True,
    kv8=True,
    ln_fused=True,
    mm_tuned=True,
    mm_fid=DEFAULT_FID,
)


def log(*a):
    print("[qi21-serve]", *a, flush=True)


def snap32(v: int) -> int:
    return max(256, min(2048, int(round(v / 32) * 32)))


def parse_size(size_str: str | None) -> tuple[int, int]:
    if size_str and "x" in size_str.lower():
        try:
            w_s, h_s = size_str.lower().split("x", 1)
            return snap32(int(w_s)), snap32(int(h_s))
        except ValueError:
            pass
    return 1024, 1024


class QI21Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self._job_q: queue.Queue = queue.Queue()
        self.ready = False
        self.load_s = 0.0
        self.req_count = 0

        t0 = time.perf_counter()
        log(f"Opening p150a device={os.environ.get('TT_VISIBLE_DEVICES', '?')} model={MDIR} mode={DEFAULT_MODE} cache={os.environ.get('QI21_CACHE')}")
        self.dev = open_dev()
        self.cfg = Cfg(**F_BASE)
        self.m = QI21(self.dev, MDIR, self.cfg, cache_dir=os.environ.get("QI21_CACHE"), log=log)
        self.enc = EncTT(self.dev, MDIR, log=log)
        tv = AutoencoderKLQwenImage21.from_pretrained(MDIR, subfolder="vae", torch_dtype=torch.float32).eval()
        self.vae = VaeDecTT(self.dev, tv)
        self.vae.cfg_dram_all = True
        self.vmean = torch.tensor(tv.config.latents_mean).view(1, 64, 1, 1)
        self.vstd = torch.tensor(tv.config.latents_std).view(1, 64, 1, 1)
        del tv

        self.sched = FlowMatchEulerDiscreteScheduler.from_pretrained(MDIR, subfolder="scheduler")
        self.smp = Sampler(self.m, traced=os.environ.get("QI21_TRACE", "1") == "1")
        self.hp: HostProj | None = None
        self.prep: RefPrep | None = None
        if DEFAULT_MODE == "edit":
            self._ensure_edit_tools()

        # Quick warmup compile on 1024x1024? Wait: defer first trace capture to real requested size so 1024x1024
        # or 1920x1088 runs straight into user's target resolution cleanly.
        ttnn.synchronize_device(self.dev)
        self.load_s = round(time.perf_counter() - t0, 1)
        self.ready = True
        log(f"READY in {self.load_s}s | Listening on {HOST}:{PORT}")

    def _ensure_edit_tools(self) -> None:
        if self.hp is None:
            self.hp = HostProj(model_dir=MDIR)
        if self.prep is None:
            from vae_enc_tt import VaeEncTT
            from vis_tt import VisTT

            self.prep = RefPrep(log=log, model_dir=MDIR)
            self.prep.vis_tt = VisTT(self.dev, self.prep.vis(), log=log)
            self.prep.vae_enc_tt = VaeEncTT(self.dev, self.prep.vae())

    def _schedule(self, n_tokens: int, steps: int):
        c = self.sched.config
        if getattr(c, "use_dynamic_shifting", False):
            m = (c.max_shift - c.base_shift) / (c.max_image_seq_len - c.base_image_seq_len)
            mu = n_tokens * m + c.base_shift - m * c.base_image_seq_len
            self.sched.set_timesteps(sigmas=np.linspace(1.0, 1.0 / max(1, steps), max(1, steps)), mu=mu)
        else:
            self.sched.set_timesteps(max(1, steps))
        return self.sched.timesteps.clone(), self.sched.sigmas.clone().float()

    def submit(self, body: dict) -> dict:
        out_q: queue.Queue = queue.Queue()
        self._job_q.put((body, out_q))
        tag, payload = out_q.get()
        if tag == "err":
            raise payload
        return payload

    def run_worker_loop(self) -> None:
        while True:
            job = self._job_q.get()
            if job is None:
                break
            body, out_q = job
            try:
                res = self._generate_main(body)
                out_q.put(("ok", res))
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                out_q.put(("err", exc))

    def close(self) -> None:
        try:
            self.smp.release()
        except Exception:
            pass
        try:
            ttnn.close_mesh_device(self.dev)
        except Exception:
            pass
        print("qwen-image-21: device closed", flush=True)

    def _generate_main(self, body: dict) -> dict:
        with self.lock:
            self.req_count += 1
            req_id = self.req_count
            prompt = str(body.get("prompt") or "")
            w, h = parse_size(body.get("size"))
            lh, lw = h // 16, w // 16
            extra = body.get("extra") if isinstance(body.get("extra"), dict) else {}
            default_steps = 8 if (DEFAULT_MODE == "turbo" or "turbo" in str(body.get("model", "")).lower()) else 40
            steps = int(body.get("steps") or extra.get("steps") or default_steps)
            steps = max(1, min(60, steps))
            seed = int(body.get("seed") if body.get("seed") is not None else extra.get("seed", 0))
            count = max(1, min(4, int(body.get("n") or 1)))
            ref_res = snap32(int(extra.get("ref_resolution") or body.get("ref_resolution") or 768))

            # Decode reference images if edit request
            raw_refs: list[str] = []
            if isinstance(body.get("images"), list):
                raw_refs = [x for x in body["images"] if isinstance(x, str) and x]
            elif isinstance(body.get("image"), str) and body["image"]:
                raw_refs = [body["image"]]

            self.smp.release()
            ts, sig = self._schedule(lh * lw, steps)
            self.smp.set_schedule(ts, sig, lh * lw)

            t_req0 = time.perf_counter()
            if not getattr(self.enc, "loaded", True):
                self.enc.reload()

            joint = None
            emb = None
            if raw_refs:
                self._ensure_edit_tools()
                assert self.prep is not None and self.hp is not None
                with tempfile.TemporaryDirectory() as td:
                    refs = []
                    for idx, b64 in enumerate(raw_refs[:16]):
                        p = Path(td) / f"ref_{idx}.png"
                        p.write_bytes(base64.b64decode(b64))
                        refs.append(self.prep.prep(str(p), ref_res, need_vis=True))
                    t_enc0 = time.perf_counter()
                    emb_t, ipm_t = encode_refs(self.enc, prompt, refs)
                    joint = self.hp.joint(emb_t, ipm_t, refs)
                    enc_s = time.perf_counter() - t_enc0
            else:
                t_enc0 = time.perf_counter()
                emb = self.enc(prompt)
                enc_s = time.perf_counter() - t_enc0

            results = []
            for idx in range(count):
                s_i = seed + idx
                g = torch.Generator("cpu").manual_seed(s_i)
                noise = torch.randn((1, 1, 64, lh, lw), generator=g, device="cpu", dtype=torch.bfloat16)
                noise = noise.view(1, 64, lh * lw).transpose(1, 2).contiguous()

                self.smp.release()
                lt, tm = self.smp.run(noise, emb, lh, lw, joint=joint)
                self.smp.release()

                t_vae0 = time.perf_counter()
                z = lt.float().transpose(1, 2).reshape(1, 64, lh, lw) * self.vstd + self.vmean
                img = self.vae(z)
                vae_s = time.perf_counter() - t_vae0

                arr = ((img[0].permute(1, 2, 0).clamp(-1, 1) * 0.5 + 0.5) * 255).round().to(torch.uint8).numpy()
                pil = Image.fromarray(arr, "RGBA" if arr.shape[2] == 4 else "RGB")
                rgb = Image.new("RGB", pil.size, (255, 255, 255))
                rgb.paste(pil, mask=pil.getchannel("A") if pil.mode == "RGBA" else None)
                buf = io.BytesIO()
                rgb.save(buf, format="PNG")
                b64_out = base64.b64encode(buf.getvalue()).decode("ascii")
                results.append({"b64_json": b64_out, "revised_prompt": prompt})
                log(
                    f"req#{req_id}.{idx} size={w}x{h} steps={steps} refs={len(raw_refs)} "
                    f"enc={enc_s:.2f}s denoise={tm['denoise_s']:.2f}s vae={vae_s:.2f}s total={time.perf_counter()-t_req0:.2f}s"
                )

            return {"created": int(time.time()), "data": results}


ENGINE: QI21Engine | None = None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _json(self, code: int, obj: dict):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.split("?")[0] == "/health":
            ok = bool(ENGINE and ENGINE.ready)
            self._json(200, {"status": "ok" if ok else "loading", "ready": ok, "load_s": ENGINE.load_s if ENGINE else 0.0})
            return
        self._json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})

    def do_POST(self):
        path = self.path.split("?")[0]
        if path not in ("/v1/images/generations", "/v1/images/edits"):
            self._json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})
            return
        if ENGINE is None or not ENGINE.ready:
            self._json(503, {"error": {"message": "model loading", "type": "server_error"}})
            return
        try:
            clen = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(clen).decode("utf-8"))
            res = ENGINE.submit(body)
            self._json(200, res)
        except Exception as exc:  # noqa: BLE001
            self._json(500, {"error": {"message": str(exc), "type": "server_error"}})


class ReusableHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    global ENGINE
    ENGINE = QI21Engine()
    srv = ReusableHTTPServer((HOST, PORT), Handler)
    threading.Thread(target=srv.serve_forever, name="qi21-http", daemon=True).start()

    def _stop(signum, frame):
        if ENGINE is not None:
            ENGINE._job_q.put(None)
        else:
            raise SystemExit(0)

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    try:
        ENGINE.run_worker_loop()
    finally:
        srv.shutdown()
        srv.server_close()
        ENGINE.close()


if __name__ == "__main__":
    main()
