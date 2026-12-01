"""Completion-only tokenization: prompt tokens get label -100, so only SQL is trained on."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from text2sql.data.prompt import Message

IGNORE_INDEX = -100


@dataclass
class TokenizedSplit:
    """Tokenized rows plus how many examples were dropped for length."""

    rows: list[dict[str, list[int]]] = field(default_factory=list)
    dropped: int = 0
    max_tokens_seen: int = 0


def tokenize_completion_only(tokenizer: Any, messages: list[Message]) -> dict[str, list[int]]:
    """Tokenize a conversation, masking everything before the final assistant reply.

    The prompt is rendered exactly as at inference time (``add_generation_prompt=True``) and
    tokenized on its own, so training and inference see identical prompt token ids. The
    completion keeps the end-of-turn token, so the model learns to stop.
    """
    if messages[-1]["role"] != "assistant":
        raise ValueError("the last message must be the assistant reply")
    prompt = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True
    )
    full = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    if not full.startswith(prompt):
        raise ValueError("chat template does not extend the generation prompt")
    completion = full[len(prompt) :].rstrip("\n")
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    completion_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]
    input_ids = list(prompt_ids) + list(completion_ids)
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": [IGNORE_INDEX] * len(prompt_ids) + list(completion_ids),
    }


def tokenize_split(
    tokenizer: Any, conversations: Iterable[list[Message]], max_seq_length: int
) -> TokenizedSplit:
    """Tokenize conversations, dropping (and counting) those over ``max_seq_length``.

    Over-long examples are dropped rather than truncated, because truncation would cut off
    either the schema or the SQL and teach the model something false.
    """
    out = TokenizedSplit()
    for messages in conversations:
        row = tokenize_completion_only(tokenizer, messages)
        out.max_tokens_seen = max(out.max_tokens_seen, len(row["input_ids"]))
        if len(row["input_ids"]) > max_seq_length:
            out.dropped += 1
        else:
            out.rows.append(row)
    return out
