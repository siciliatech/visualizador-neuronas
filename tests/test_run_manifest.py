import server


class _FakeParam:
    def __init__(self):
        self.device = "cpu"
        self.dtype = "torch.float32"


class _FakeBridge:
    def parameters(self):
        return iter([_FakeParam()])


def test_build_run_manifest_has_core_fields():
    req = server.GenerateRequest(
        model="gpt2",
        prompt="hola",
        tokens=3,
        seed=7,
        capture_all=True,
        params=server.SamplingParams(mode="greedy", repetition_penalty=1.0),
    )
    manifest = server.build_run_manifest(
        model_key="gpt2",
        spec=server.MODEL_REGISTRY["gpt2"],
        model={
            "bridge": _FakeBridge(),
            "architecture": "dense",
            "unit": "neuron",
            "module_path": "blocks.{layer}.mlp.hook_post",
        },
        req=req,
        generation_seed=7,
        selected_layer=0,
        layers_meta=[{"layer": 0, "architecture": "dense", "unit": "neuron", "units": 3072}],
        active_params={"total_params": 100, "active_params": 100, "active_fraction": 1.0},
        neurons_per_layer=3072,
        n_layers=12,
    )
    assert manifest["schema_version"] == 1
    assert manifest["model"]["key"] == "gpt2"
    assert manifest["model"]["hf_id"] == "gpt2"
    assert manifest["model"]["device"] == "cpu"
    assert manifest["model"]["dtype"] == "float32"
    assert manifest["request"]["seed"] == 7
    assert manifest["request"]["capture_all"] is True
    assert manifest["request"]["params"]["mode"] == "greedy"
    assert manifest["active_params"]["active_fraction"] == 1.0
