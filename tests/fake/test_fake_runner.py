import httpx


def test_manifest_valid():
    from pathlib import Path
    from moatgate.plugins.manifest import load_manifest
    m = load_manifest(Path(__file__).resolve().parents[2] / "moatgate.yaml")
    assert m.id == "qwen-image-21" and m.licence.osi is False


def test_image_gen(runner):
    base, _ = runner
    r = httpx.post(base + "/v1/images/generations", json={"model": "qwen-image-21", "prompt": "moat", "size": "1920x1088"}, timeout=10)
    assert r.status_code == 200 and r.json()["data"][0]["b64_json"]
