"""Targeted tests for audit fixes: bounded downloads and bounded ZIP reads."""
from __future__ import annotations

import io
import zipfile

import pytest

import core.config_manager as cm
from core.io_utils import read_zip_entry_limited


class _FakeResponse:
    def __init__(self, payload: bytes, content_length: str | None = None):
        self._buf = io.BytesIO(payload)
        self.headers = {}
        if content_length is not None:
            self.headers["Content-Length"] = content_length

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_download_file_atomic_writes_and_cleans_tmp(tmp_path, monkeypatch):
    dest = tmp_path / "model.onnx"
    monkeypatch.setattr(cm, "open_url", lambda req, timeout=30: _FakeResponse(b"abcdef", "6"))

    out = cm.download_file_atomic("https://example.invalid/m.onnx", str(dest), max_bytes=10)
    assert out == str(dest)
    assert dest.read_bytes() == b"abcdef"
    assert not list(tmp_path.glob(".*.tmp"))


def test_download_file_atomic_rejects_oversized_content_length(tmp_path, monkeypatch):
    dest = tmp_path / "model.onnx"
    monkeypatch.setattr(cm, "open_url", lambda req, timeout=30: _FakeResponse(b"x", "9999"))

    with pytest.raises(ValueError, match="límite seguro"):
        cm.download_file_atomic("https://example.invalid/m.onnx", str(dest), max_bytes=10)
    assert not dest.exists()
    assert not list(tmp_path.glob(".*.tmp"))


def test_download_file_atomic_rejects_oversized_stream_without_header(tmp_path, monkeypatch):
    dest = tmp_path / "model.onnx"
    monkeypatch.setattr(
        cm, "open_url", lambda req, timeout=30: _FakeResponse(b"0123456789ABCDEF", "not-a-num")
    )

    with pytest.raises(ValueError, match="límite seguro"):
        cm.download_file_atomic(
            "https://example.invalid/m.onnx", str(dest), max_bytes=10, chunk_size=4
        )
    assert not dest.exists()
    assert not list(tmp_path.glob(".*.tmp"))


def test_read_zip_entry_limited_allows_and_blocks(tmp_path):
    zpath = tmp_path / "sample.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("ok.json", b"{}")
        zf.writestr("big.bin", b"A" * 1024)

    with zipfile.ZipFile(zpath, "r") as zf:
        assert read_zip_entry_limited(zf, "ok.json", max_bytes=10) == b"{}"
        with pytest.raises(ValueError, match="tamaño máximo"):
            read_zip_entry_limited(zf, "big.bin", max_bytes=100)
        with pytest.raises(KeyError):
            read_zip_entry_limited(zf, "missing.json", max_bytes=10)


def test_download_file_atomic_cleans_tmp_on_stream_error(tmp_path, monkeypatch):
    dest = tmp_path / "broken.onnx"

    class _BoomResp:
        headers = {"Content-Length": "100"}
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self, size=-1): raise IOError("network reset")

    monkeypatch.setattr(cm, "open_url", lambda req, timeout=30: _BoomResp())
    with pytest.raises(IOError, match="network reset"):
        cm.download_file_atomic("https://example.invalid/b.onnx", str(dest), max_bytes=200)
    assert not dest.exists()
    assert not list(tmp_path.glob(".*.tmp"))
