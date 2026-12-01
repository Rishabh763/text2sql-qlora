"""LoRA parameter arithmetic, used for documentation and sanity checks."""

from __future__ import annotations

from typing import Any


def lora_layer_params(d_in: int, d_out: int, r: int) -> int:
    """Trainable parameters of one LoRA layer: A is r x d_in and B is d_out x r."""
    return r * (d_in + d_out)


def qwen2_lora_params(config: Any, r: int) -> int:
    """LoRA parameters when adapting q, k, v, o, gate, up and down projections of Qwen2."""
    hidden, mlp = config.hidden_size, config.intermediate_size
    head = hidden // config.num_attention_heads
    kv = config.num_key_value_heads * head
    per_layer = (
        lora_layer_params(hidden, hidden, r)  # q_proj
        + 2 * lora_layer_params(hidden, kv, r)  # k_proj, v_proj
        + lora_layer_params(hidden, hidden, r)  # o_proj
        + 3 * lora_layer_params(hidden, mlp, r)  # gate_proj, up_proj, down_proj
    )
    return per_layer * config.num_hidden_layers
