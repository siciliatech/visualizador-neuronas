import pytest
import torch

import server


def test_runtime_manifest_incluye_config_gpu():
    manifest = server.runtime_manifest()
    assert "device_config" in manifest
    assert "dtype_config" in manifest
    assert "min_vram_gb" in manifest
    assert "logit_lens_enabled" in manifest


def test_resolve_device_auto_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    if hasattr(torch.backends, "mps"):
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert server.resolve_device("auto") == "cpu"


def test_resolve_dtype_auto_cuda_bf16(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert server.resolve_dtype("cuda", "auto") == torch.bfloat16


def test_guard_vram_falla_si_no_alcanza(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (2 * 1024**3, 16 * 1024**3))
    with pytest.raises(server.ModelLoadError):
        server.guard_vram("cuda", min_gb=4)


def test_model_registry_incluye_presets_gpu():
    for key in ["olmoe-1b-7b", "mixtral-8x7b", "llama-3.1-8b"]:
        assert key in server.MODEL_REGISTRY
        assert server.MODEL_REGISTRY[key].get("min_vram_gb", 0) > 0
