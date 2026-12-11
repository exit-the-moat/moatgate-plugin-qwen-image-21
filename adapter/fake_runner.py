"""Fake runner for MOATGATE_FAKE=1: serves /v1/images/generations for Qwen-Image 2.1 without cards."""

from moatgate_runner import Runner
from moatgate_runner.fakes import build_image, fake_load


def main() -> None:
    r = Runner("qwen-image-21", close_marker="qwen-image-21: device closed (fake)")
    build_image(r, ["1920x1088", "1024x1024"])
    r.on_close(lambda: r.log("closing qwen-image-21"))
    r.run(lambda rr: fake_load(rr, open_s=0.6, load_s=1.8, warm_s=1.0, cache_s=2.5))


if __name__ == "__main__":
    main()
