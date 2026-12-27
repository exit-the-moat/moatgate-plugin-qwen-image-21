# Changelog

## 1.3.0

- Wire persistent HTTP backend (`serve.sh` + `adapter/serve_qi21.py`) keeping QI21, EncTT, VaeDecTT, and Edit reference tools warm on card across `/v1/images/generations` and `/v1/images/edits`.

## 1.2.0

- Add `qwen-image-21-edit` (`1card-edit`) and `qwen-image-21-turbo` (`1card-turbo` using `Qwen/Qwen-Image-2.1-Turbo`), plus `POST /v1/images/edits` and `/opt/qwen-image-21` harness candidate paths.

## 1.0.0

- Initial plugin skeleton for Qwen-Image 2.1 (1 card, LoFi/HiFi2, Qwen Research License gate).
