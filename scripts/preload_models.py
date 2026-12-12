#!/usr/bin/env python3
"""Precarga modelos en el cache de Hugging Face para uso offline.

Uso:
  python scripts/preload_models.py qwen2.5-0.5b-instruct mixtral-tiny
  python scripts/preload_models.py --all
"""

from __future__ import annotations

import argparse
import os

from huggingface_hub import snapshot_download

# Mapa mínimo para no depender de importar server.py y sus dependencias pesadas
# en contextos donde solo se quiere precargar.
KNOWN_MODELS = {
    "qwen2.5-0.5b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "mixtral-tiny": "yujiepan/mixtral-8xtiny-random",
}


def resolve_repo(model: str) -> str:
    if model in KNOWN_MODELS:
        return KNOWN_MODELS[model]
    if "/" in model:
        return model
    raise SystemExit(f"Modelo desconocido: {model}. Usa una clave conocida o un repo HF.")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*", help="Claves de MODELS o repos HF")
    parser.add_argument("--all", action="store_true", help="Precarga todos los modelos conocidos")
    args = parser.parse_args()

    models = list(args.models)
    if args.all or not models:
        models = list(KNOWN_MODELS.keys())

    hf_home = os.environ.get("HF_HOME")
    print(f"HF_HOME={hf_home or '(default)'}")
    for model in models:
        repo = resolve_repo(model)
        print(f"Descargando {model} -> {repo} ...", flush=True)
        path = snapshot_download(repo_id=repo, resume_download=True)
        print(f"  listo: {path}", flush=True)
    print("Precarga completa.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
