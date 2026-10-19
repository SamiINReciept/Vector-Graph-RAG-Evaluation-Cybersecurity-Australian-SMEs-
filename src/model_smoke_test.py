"""
Per-model load/generate smoke test. Loads each of the 6 models in
turn, generates on a single fixed prompt, and reports whether it loaded OK,
its dtype, peak VRAM, tokens/sec, and whether a <think> block leaked into
the output. This is the gate before any model enters a full sweep.
"""

from __future__ import annotations

import argparse
import time
from typing import Dict, List, Tuple

import pandas as pd
import torch

from .config_loader import load_config
from .llm_backend import LLMBackend, LLMConfig

FIXED_PROMPT = (
    "In two sentences, explain why small businesses should apply security "
    "patches promptly."
)

MODELS: List[Tuple[str, str]] = [
    ("llama", "config/vector_llama.yaml"),
    ("mistral", "config/vector_mistral.yaml"),
    ("qwen", "config/vector_qwen.yaml"),
    ("qwen35", "config/vector_qwen35.yaml"),
    ("ministral3", "config/vector_ministral3.yaml"),
    ("olmo3", "config/vector_olmo3.yaml"),
]


def smoke_test_one(model_key: str, config_path: str, prompt: str) -> Dict:
    cfg = load_config(config_path)
    llm_cfg = LLMConfig(**cfg["llm"])

    result = {
        "model": model_key,
        "model_name": llm_cfg.model_name,
        "loaded_ok": False,
        "dtype": llm_cfg.dtype,
        "vram_peak_gb": None,
        "tokens_per_sec": None,
        "has_think_block": None,
        "error": "",
    }

    torch.cuda.reset_peak_memory_stats()
    backend = None
    try:
        backend = LLMBackend(llm_cfg)
        result["loaded_ok"] = True

        t0 = time.time()
        output = backend.generate(prompt)
        elapsed = max(time.time() - t0, 1e-6)

        n_tokens = len(backend.tokenizer(output)["input_ids"])
        result["tokens_per_sec"] = n_tokens / elapsed
        result["has_think_block"] = "<think>" in output.lower()
        result["vram_peak_gb"] = torch.cuda.max_memory_allocated() / (1024**3)
    except Exception as e:
        result["error"] = str(e)
    finally:
        if backend is not None:
            del backend
        torch.cuda.empty_cache()

    return result


def main():
    parser = argparse.ArgumentParser(description="Per-model load/generate smoke test")
    parser.add_argument("--prompt", default=FIXED_PROMPT)
    args = parser.parse_args()

    rows = []
    for model_key, config_path in MODELS:
        print(f"\n=== Smoke testing '{model_key}' ===")
        row = smoke_test_one(model_key, config_path, args.prompt)
        print(row)
        rows.append(row)

    df = pd.DataFrame(rows)
    print("\n=== Smoke test summary ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
