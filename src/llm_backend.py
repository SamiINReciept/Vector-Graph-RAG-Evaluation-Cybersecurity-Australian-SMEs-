from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import SentenceTransformer


# ---------- LLM backend ----------

@dataclass
class LLMConfig:
    model_name: str
    dtype: str = "bfloat16"  # "float16" or "bfloat16"
    device_map: str = "auto"
    max_new_tokens: int = 128
    temperature: float = 0.1
    top_p: float = 1.0

    # new guardrail knobs
    max_time: float | None = 6.0           # abort generation after N seconds
    no_repeat_ngram_size: int | None = 6   # reduce loops
    repetition_penalty: float | None = 1.05

    # chat-template support — both off by default (plain-prompt generation)
    use_chat_template: bool = False
    enable_thinking: bool = False

    # extra kwargs passed straight through to AutoTokenizer.from_pretrained,
    # e.g. Ministral 3's known tokenizer regex bug needs fix_mistral_regex=True
    tokenizer_kwargs: dict = field(default_factory=dict)

    # some BPE tokenizers (e.g. Ministral 3's) corrupt output (strips spaces
    # before punctuation) when this is left True; default True suits every
    # other model
    clean_up_tokenization_spaces: bool = True


class LLMBackend:
    _UNSET = object()  # sentinel: distinguishes "no max_time override" from "override=None"

    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg

        # Choose torch dtype
        if cfg.dtype == "bfloat16":
            torch_dtype = torch.bfloat16
        elif cfg.dtype == "float16":
            torch_dtype = torch.float16
        else:
            torch_dtype = torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, **cfg.tokenizer_kwargs)
        # Some models need this
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                cfg.model_name,
                torch_dtype=torch_dtype,
                device_map=cfg.device_map,
            )
        except ValueError:
            # Some checkpoints (e.g. multimodal Ministral 3) aren't registered
            # under AutoModelForCausalLM. Fall back to the image-text-to-text
            # auto-class; we only ever use text generation, so the unused
            # vision tower is loaded but harmless.
            from transformers import AutoModelForImageTextToText

            self.model = AutoModelForImageTextToText.from_pretrained(
                cfg.model_name,
                torch_dtype=torch_dtype,
                device_map=cfg.device_map,
            )

    @torch.inference_mode()
    def generate(self, prompt: str, max_new_tokens: Optional[int] = None, max_time=_UNSET) -> str:
        """
        Safe, constrained generation with guardrails to prevent rambling,
        repetition, and runaway generation time.
        """

        # Use config value if caller does not specify
        max_new_tokens = max_new_tokens or self.cfg.max_new_tokens
        # max_time=None is a valid override (no wall-clock cap), so it can't
        # use the same `or` fallback as max_new_tokens — use a sentinel to
        # tell "caller didn't pass max_time" apart from "caller passed None".
        effective_max_time = self.cfg.max_time if max_time is self._UNSET else max_time

        # Tokenize
        if self.cfg.use_chat_template:
            inputs = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                enable_thinking=self.cfg.enable_thinking,
                return_tensors="pt",
                return_dict=True,
            ).to(self.model.device)
        else:
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(self.model.device)

        # --- Guardrails ---
        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            do_sample=self.cfg.temperature > 0,
            temperature=self.cfg.temperature,
            top_p=self.cfg.top_p,
            pad_token_id=self.tokenizer.pad_token_id,
        )

        # Add guardrails only if configured
        if effective_max_time is not None:
            gen_kwargs["max_time"] = effective_max_time

        if hasattr(self.cfg, "no_repeat_ngram_size") and self.cfg.no_repeat_ngram_size is not None:
            gen_kwargs["no_repeat_ngram_size"] = self.cfg.no_repeat_ngram_size

        if hasattr(self.cfg, "repetition_penalty") and self.cfg.repetition_penalty is not None:
            gen_kwargs["repetition_penalty"] = self.cfg.repetition_penalty

        # --- Generate ---
        output_ids = self.model.generate(
            **inputs,
            **gen_kwargs,
        )

        # Extract *new* tokens only
        gen_start = inputs["input_ids"].shape[1]
        generated_tokens = output_ids[0, gen_start:]

        # Decode safely
        text = self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=self.cfg.clean_up_tokenization_spaces,
        )

        return text.strip()



# ---------- Embedding backend ----------

@dataclass
class EmbeddingConfig:
    model_name: str = "BAAI/bge-m3"
    device: str = "cuda"
    batch_size: int = 16


class EmbeddingBackend:
    def __init__(self, cfg: EmbeddingConfig):
        self.cfg = cfg
        self.model = SentenceTransformer(cfg.model_name, device=cfg.device)

    def embed(self, texts: List[str]) -> List[list]:
        """
        Returns a list of embedding vectors (as Python lists for easy JSON/Chroma).
        """
        vectors = self.model.encode(
            texts,
            batch_size=self.cfg.batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.tolist()
