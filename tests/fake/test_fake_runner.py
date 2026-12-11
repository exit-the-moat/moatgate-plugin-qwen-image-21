import httpx


def test_manifest_valid():
    from pathlib import Path
    from moatgate.plugins.manifest import load_manifest
    m = load_manifest(Path(__file__).resolve().parents[2] / "moatgate.yaml")
    assert m.id == "qwen-image-21" and m.licence.osi is False
    assert set(m.model_names) == {"qwen-image-21", "qwen-image-21-edit", "qwen-image-21-turbo"}
    assert [t.name for t in m.topologies] == ["1card", "1card-edit", "1card-turbo"]


def test_image_gen(runner):
    base, _ = runner
    r = httpx.post(base + "/v1/images/generations", json={"model": "qwen-image-21", "prompt": "moat", "size": "1920x1088"}, timeout=10)
    assert r.status_code == 200 and r.json()["data"][0]["b64_json"]
    re = httpx.post(base + "/v1/images/edits", json={"model": "qwen-image-21-edit", "prompt": "edit", "size": "1920x1088", "images_b64": []}, timeout=10)
    assert re.status_code == 200 and re.json()["data"][0]["b64_json"]
