"""Real runner: wraps qi21_tt.py + enc_tt.py + vae_tt.py behind the Moatgate runner contract.

TODO(phase 1a/2, needs the card):
- Load Qwen3-VL encoder, 7.1B single-stream DiT (LoFi matmuls approved by eye), and 2D VAE decoder on 1 p150a;
- Expose POST /v1/images/generations (1920x1088 cropped to 1920x1080, 1024x1024);
- Cleanly close the device on SIGTERM and print the close marker.
"""

import sys


def main() -> None:
    sys.stderr.write("qwen-image-21: real card adapter is not implemented yet. "
                     "Run Moatgate with MOATGATE_FAKE=1 to use the fake runner.\n")
    sys.exit(2)


if __name__ == "__main__":
    main()
