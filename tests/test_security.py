import base64
import io
import zipfile

import pytest
from PIL import Image

import sdmux.modelinfo.headers as headers
import sdmux.modelinfo.lookups as lk
from sdmux.cli import main
from sdmux.types import decode_image, load_image

from .fakes import a1111_server


def png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(buffer, format="PNG")
    return buffer.getvalue()


def test_decode_image_never_reads_a_path(tmp_path):
    path = tmp_path / "local.png"
    path.write_bytes(png_bytes())
    assert load_image(str(path)).size == (4, 4)
    with pytest.raises(ValueError):
        decode_image(str(path))
    assert decode_image(base64.b64encode(png_bytes()).decode()).size == (4, 4)
    assert decode_image("data:image/png;base64," + base64.b64encode(png_bytes()).decode()).size == (4, 4)


def test_oversized_data_pkl_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(headers, "MAX_PICKLE", 1024)
    path = tmp_path / "bomb.ckpt"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("archive/data.pkl", b"\0" * 4096)
    with pytest.raises(headers.HeaderError):
        headers.read_header(path)


def test_lookups_only_send_wellformed_values(tmp_path, monkeypatch):
    monkeypatch.setenv("SDMUX_CACHE_DIR", str(tmp_path / "cache"))
    seen = []
    monkeypatch.setattr(lk, "_get_json", lambda url, timeout, headers=None: (seen.append(url), (404, None))[1])
    monkeypatch.setattr(lk, "civitai_lookup", lambda *a, **k: seen.append("civitai"))
    assert lk.lookup_all("../../evil?x=" + "a" * 50) == []
    assert not lk.lookup_huggingface(["../../api/whoami", "a/b?c", "org/../x"]).found
    assert not seen


def test_cli_escapes_control_characters(capsys):
    with a1111_server() as s:
        name = "evil\x1b]0;pwned\x07"
        s.routes[("GET", "/sdapi/v1/sd-models")] = lambda r: [{"title": name, "model_name": name, "filename": "/x/evil.safetensors"}]
        assert main(["models", s.url]) == 0
    out = capsys.readouterr().out
    assert "\x1b" not in out and "\x07" not in out and "\\x1b" in out
