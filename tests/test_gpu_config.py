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


@pytest.mark.parametrize("key", ["olmoe-1b-7b", "mixtral-8x7b", "llama-3.1-8b"])
def test_modelo_grande_se_rechaza_en_cpu_sin_soltar_el_actual(monkeypatch, key):
    monkeypatch.setattr(server, "resolve_device", lambda: "cpu")
    monkeypatch.setattr(server, "ALLOW_LARGE_CPU", False)
    monkeypatch.setattr(server.AutoTokenizer, "from_pretrained", lambda *_: pytest.fail("descargó"))
    bridge = object()
    monkeypatch.setitem(server._current, "key", "gpt2")
    monkeypatch.setitem(server._current, "bridge", bridge)

    with pytest.raises(server.ModelLoadError, match="GPU"):
        server.load_model(key)

    assert server._current["key"] == "gpt2"
    assert server._current["bridge"] is bridge


def test_guard_cpu_deja_pasar_modelos_chicos_gpu_y_opt_in(monkeypatch):
    big = server.MODEL_REGISTRY["mixtral-8x7b"]
    server.guard_cpu("cpu", server.MODEL_REGISTRY["gpt2"])
    server.guard_cpu("cuda", big)
    monkeypatch.setattr(server, "ALLOW_LARGE_CPU", True)
    server.guard_cpu("cpu", big)
