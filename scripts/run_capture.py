#!/usr/bin/env python3
"""Ejecuta una captura de activaciones sin la interfaz web.

Útil para reproducibilidad, enseñanza (generar el manifiesto de una corrida) y
para investigación (base de corridas por lote). Carga el modelo con el mismo
motor que el servidor, genera tokens y escribe un JSON con manifiesto, resumen y
pasos capturados.

Ejemplos:

    python scripts/run_capture.py --model gpt2 --prompt "Hola" --tokens 5
    python scripts/run_capture.py --model gpt2 --prompt "Hola" --tokens 5 \
        --capture-all --output corrida.json
    python scripts/run_capture.py --model gpt2 --prompt "Hola" --tokens 5 \
        --ablate 0:10 --seed 42 --output ablacion.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import server  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Captura una corrida del visualizador en JSON.")
    parser.add_argument(
        "--model", default=server.DEFAULT_MODEL, choices=sorted(server.MODEL_REGISTRY)
    )
    parser.add_argument("--prompt", default=server.DEFAULT_PROMPT)
    parser.add_argument("--tokens", type=int, default=5)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--capture-all", action="store_true")
    parser.add_argument("--layer", type=int, default=0, help="Capa visible / reportada en steps")
    parser.add_argument("--ablate", default=None, help="Ablación CAPA:NEURONA o CAPA:EXPERTO")
    parser.add_argument("--mode", choices=["greedy", "sample"], default="greedy")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--no-repeat-ngram", type=int, default=0)
    parser.add_argument("--output", "-o", default=None, help="Archivo JSON de salida")
    parser.add_argument("--pretty", action="store_true", help="Indentar JSON")
    return parser.parse_args()


def parse_ablation(value: str | None) -> server.AblationSpec | None:
    if value is None:
        return None
    layer_text, neuron_text = value.split(":", 1)
    return server.AblationSpec(layer=int(layer_text), neuron=int(neuron_text))


def build_request(args: argparse.Namespace) -> server.GenerateRequest:
    return server.GenerateRequest(
        model=args.model,
        prompt=args.prompt,
        tokens=args.tokens,
        seed=args.seed,
        capture_all=args.capture_all,
        ablation=parse_ablation(args.ablate),
        params=server.SamplingParams(
            mode=args.mode,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            no_repeat_ngram=args.no_repeat_ngram,
        ),
    )


def run(req: server.GenerateRequest, *, selected_layer: int = 0) -> dict:
    state = server.load_model(req.model)
    spec = server.MODEL_REGISTRY[req.model]
    n_layers = len(state["labels"])
    selected_layer = max(0, min(selected_layer, n_layers - 1))
    ablation = (req.ablation.layer, req.ablation.neuron_list()) if req.ablation else None

    if ablation is not None:
        ablation_layer, ablation_units = ablation
        if not (0 <= ablation_layer < n_layers):
            raise ValueError(f"capa de ablación fuera de rango: {ablation_layer}")
        info = server.layer_meta(state, ablation_layer)
        limit = info.get("units") or state["neurons_per_layer"]
        for unit in ablation_units:
            if not (0 <= unit < limit):
                raise ValueError(f"neurona/experto de ablación fuera de rango: {unit}")

    generation_seed = req.seed if req.seed is not None else int(torch.seed() % (2**31))
    torch.manual_seed(generation_seed)

    tokenizer = state["tokenizer"]
    eos_ids = server.eos_token_ids(tokenizer)
    curr_ids = server.build_input_ids(tokenizer, req.prompt, spec["chat"])
    seen_ids = curr_ids[0].tolist()
    generated_ids: list[int] = []
    generated_text = ""
    decode_state = None
    use_kv = server.USE_KV_CACHE
    past = None

    with torch.inference_mode():
        logits, activations, attention, decode_state, past, _ = server.forward_once(
            curr_ids,
            state,
            decode_state,
            context_ids=list(seen_ids),
            past=None,
            use_cache=use_kv,
            ablation=ablation,
        )
        if use_kv and past is None:
            use_kv = False
        neurons = (
            len(next(iter(activations.values()))) if activations else state["neurons_per_layer"]
        )

        routing = attention.get("routing") or {}
        layers_meta = state.get("layers_meta") or []
        n_experts = state.get("n_experts")
        router_top_k = state.get("router_top_k")
        if routing:
            n_experts = max((info["n_experts"] for info in routing.values()), default=n_experts)
            router_top_k = max((info["top_k"] for info in routing.values()), default=router_top_k)
        active_params = server.active_params_summary(state["bridge"], layers_meta, routing)
        manifest = server.build_run_manifest(
            model_key=req.model,
            spec=spec,
            model=state,
            req=req,
            generation_seed=generation_seed,
            selected_layer=selected_layer,
            layers_meta=layers_meta,
            active_params=active_params,
            neurons_per_layer=neurons,
            n_layers=n_layers,
        )

        steps = []
        stop_reason = "limit"
        for step in range(req.tokens):
            next_token_id = server.sample_next_token(logits[:, -1, :], seen_ids, req.params)
            if next_token_id in eos_ids:
                stop_reason = "eos"
                break
            curr_ids = torch.cat([curr_ids, torch.tensor([[next_token_id]])], dim=-1)
            seen_ids.append(next_token_id)
            generated_ids.append(next_token_id)
            delta, generated_text = server.decode_delta(tokenizer, generated_ids, generated_text)

            step_payload = {
                "token": delta,
                "token_id": next_token_id,
                "activations": {
                    key: [round(float(v), 6) for v in values] for key, values in activations.items()
                }
                if req.capture_all
                else {
                    f"layer_{selected_layer}": [
                        round(float(v), 6) for v in activations.get(f"layer_{selected_layer}", [])
                    ]
                },
                "routing": attention.get("routing") or {},
            }
            steps.append(step_payload)

            # Después del último token no hace falta otro forward.
            if step + 1 >= req.tokens:
                break

            logits, activations, attention, decode_state, past, _ = server.forward_once(
                curr_ids[:, -1:] if use_kv else curr_ids,
                state,
                decode_state,
                context_ids=list(seen_ids),
                past=past,
                use_cache=use_kv,
                ablation=ablation,
            )
            if use_kv and past is None:
                use_kv = False

    return {
        "manifest": manifest,
        "summary": {
            "generated_text": generated_text,
            "tokens_generated": len(generated_ids),
            "stop_reason": stop_reason,
            "seed": generation_seed,
            "capture_all": req.capture_all,
        },
        "steps": steps,
    }


def main() -> int:
    args = parse_args()
    req = build_request(args)
    result = run(req, selected_layer=args.layer)
    text = json.dumps(result, ensure_ascii=False, indent=2 if args.pretty else None)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        print(args.output)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
