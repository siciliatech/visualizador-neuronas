"""Tests de la CLI de captura y de la prueba de humo, sin descargar modelos."""

import importlib.util
from pathlib import Path

import pytest
import torch

import server

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeTokenizer:
    eos_token_id = 99

    def __call__(self, text, return_tensors=None):
        return type("Encoding", (), {"input_ids": torch.tensor([[1, 2]])})()

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(96 + i) for i in ids)


class FakeBridge:
    """Bridge mínimo: el `forward_once` real corre sobre estas cachés."""

    context_level = 0

    def __init__(self):
        self.forwards = 0

    def parameters(self):
        return iter([torch.zeros(4)])

    def run_with_cache(self, ids, **kwargs):
        self.forwards += 1
        cache = {}
        for layer in range(2):
            cache[f"blocks.{layer}.mlp.hook_post"] = torch.full((1, 1, 3), layer + 1.0)
            cache[f"blocks.{layer}.attn.hook_pattern"] = torch.ones(1, 1, 1, ids.shape[-1])
        logits = torch.zeros(1, ids.shape[-1], 5)
        logits[..., 3] = 1.0
        return logits, cache


@pytest.fixture()
def bridge(monkeypatch):
    fake = FakeBridge()
    state = {
        "bridge": fake,
        "tokenizer": FakeTokenizer(),
        "labels": ["layer_0", "layer_1"],
        "neurons_per_layer": 3,
        "module_path": server.MLP_NEURON_HOOK,
        "layers_meta": [],
    }
    monkeypatch.setattr(server, "load_model", lambda key: state)
    return fake


def _request(**kwargs) -> server.GenerateRequest:
    return server.GenerateRequest(
        model="gpt2", prompt="hola", params=server.SamplingParams(mode="greedy"), **kwargs
    )


def test_run_capture_completa_una_corrida(bridge):
    result = _load_script("run_capture").run(_request(tokens=2, seed=1, capture_all=True))

    assert result["summary"]["generated_text"] == "cc"
    assert result["summary"]["tokens_generated"] == 2
    assert [set(step["activations"]) for step in result["steps"]] == [{"layer_0", "layer_1"}] * 2
    # Prefill más un token: el último no necesita otro forward.
    assert bridge.forwards == 2


def test_run_capture_rechaza_ablacion_fuera_de_rango(bridge):
    run = _load_script("run_capture").run

    with pytest.raises(ValueError, match="capa"):
        run(_request(tokens=1, ablation={"layer": 9, "neuron": 0}))
    with pytest.raises(ValueError, match="neurona"):
        run(_request(tokens=1, ablation={"layer": 0, "neurons": [0, 7]}))
    assert bridge.forwards == 0


def test_smoke_espera_la_ablacion_como_la_repite_el_servidor():
    smoke = _load_script("smoke_ws")

    assert smoke.expected_ablation(None) is None
    assert (
        smoke.expected_ablation((5, 100)) == server.AblationSpec(layer=5, neuron=100).model_dump()
    )
