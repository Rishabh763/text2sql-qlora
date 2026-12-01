"""One generation interface over HF transformers (GPU) and llama-cpp-python (GGUF, CPU)."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from text2sql.data.prompt import Message
from text2sql.utils import get_logger

logger = get_logger(__name__)

MAX_NEW_TOKENS = 256


class Generator(Protocol):
    """Text generator over batches of chat prompts."""

    def generate(
        self,
        prompts: Sequence[list[Message]],
        *,
        temperature: float = 0.0,
        n: int = 1,
        max_new_tokens: int = MAX_NEW_TOKENS,
        seed: int = 42,
    ) -> list[list[str]]:
        """Return ``n`` raw completions per prompt (``temperature=0`` means greedy)."""
        ...


class HFGenerator:
    """Batched generation with transformers, optionally 4-bit and with a LoRA adapter."""

    def __init__(self, model: Any, tokenizer: Any, batch_size: int = 16) -> None:
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        # Decoder-only models must be left-padded, or short prompts continue from padding.
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        adapter: str | None = None,
        load_in_4bit: bool = True,
        batch_size: int = 16,
        device_map: str | dict[str, Any] = "auto",
    ) -> HFGenerator:
        """Load base weights (NF4 with double quantization by default) plus an adapter."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        # Emulated bf16 (T4) is slow, so require real hardware support.
        bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
        dtype = torch.bfloat16 if bf16 else torch.float16
        kwargs: dict[str, Any] = {"device_map": device_map}
        if load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
        kwargs["dtype"] = dtype if torch.cuda.is_available() else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter)
        return cls(model, tokenizer, batch_size)

    def generate(
        self,
        prompts: Sequence[list[Message]],
        *,
        temperature: float = 0.0,
        n: int = 1,
        max_new_tokens: int = MAX_NEW_TOKENS,
        seed: int = 42,
    ) -> list[list[str]]:
        """Generate in length-sorted batches; results follow input order."""
        import torch
        from transformers import GenerationConfig

        texts = [
            self.tokenizer.apply_chat_template(list(p), tokenize=False, add_generation_prompt=True)
            for p in prompts
        ]
        # A fresh config: Qwen's default adds a repetition penalty (bad for SQL, which must
        # repeat identifiers) and sampling settings that would leak into greedy decoding.
        base = self.model.generation_config
        config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            repetition_penalty=1.0,
            num_return_sequences=n,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=base.eos_token_id or self.tokenizer.eos_token_id,
            bos_token_id=base.bos_token_id,
        )
        if temperature > 0:
            torch.manual_seed(seed)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]), reverse=True)
        step = max(1, self.batch_size // n)
        outputs: list[list[str]] = [[] for _ in texts]
        for start in range(0, len(order), step):
            chunk = order[start : start + step]
            enc = self.tokenizer(
                [texts[i] for i in chunk],
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(self.model.device)
            with torch.inference_mode():
                ids = self.model.generate(**enc, generation_config=config)
            decoded = self.tokenizer.batch_decode(
                ids[:, enc["input_ids"].shape[1] :], skip_special_tokens=True
            )
            for pos, i in enumerate(chunk):
                outputs[i] = decoded[pos * n : (pos + 1) * n]
            logger.info("generated %d/%d", min(start + step, len(order)), len(order))
        return outputs


class LlamaCppGenerator:
    """Sequential CPU generation from a GGUF file using its embedded chat template."""

    def __init__(
        self, model_path: str | Path, n_ctx: int = 4096, n_threads: int | None = None
    ) -> None:
        from llama_cpp import Llama

        if not Path(model_path).is_file():
            raise FileNotFoundError(f"GGUF model not found: {model_path}")
        self._llm = Llama(
            model_path=str(model_path), n_ctx=n_ctx, n_threads=n_threads, verbose=False
        )
        self._lock = threading.Lock()  # a llama.cpp context is not thread-safe

    def generate(
        self,
        prompts: Sequence[list[Message]],
        *,
        temperature: float = 0.0,
        n: int = 1,
        max_new_tokens: int = MAX_NEW_TOKENS,
        seed: int = 42,
    ) -> list[list[str]]:
        """Generate one completion at a time."""
        outputs: list[list[str]] = []
        for prompt in prompts:
            group = []
            for j in range(n):
                with self._lock:
                    result = self._llm.create_chat_completion(
                        messages=list(prompt),
                        temperature=temperature,
                        top_p=1.0,
                        top_k=0,
                        min_p=0.0,
                        repeat_penalty=1.0,
                        max_tokens=max_new_tokens,
                        seed=seed + j,
                    )
                group.append(result["choices"][0]["message"]["content"] or "")
            outputs.append(group)
        return outputs

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """Tokenize, so this object can serve as ``serialize_schema(tokenizer=...)``."""
        with self._lock:
            return self._llm.tokenize(
                text.encode("utf-8"), add_bos=add_special_tokens, special=False
            )
