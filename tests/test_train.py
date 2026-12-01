"""Training configuration and a real (tiny, random, CPU) TRL training run."""

import importlib.util
import math
from pathlib import Path

import pytest

from text2sql.data.prompt import build_messages
from text2sql.train.lora_math import qwen2_lora_params
from text2sql.train.masking import tokenize_split
from text2sql.train.sft import parse_args, resolve_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = str(ROOT / "configs" / "train.yaml")
needs_torch = pytest.mark.skipif(
    any(importlib.util.find_spec(m) is None for m in ("torch", "trl", "peft")),
    reason="torch/trl/peft not installed",
)


def cfg_from(*argv):
    return resolve_config(parse_args(["--config", CONFIG, *argv]))


def test_config_matches_spec():
    cfg = cfg_from()
    lora, train = cfg["lora"], cfg["train"]
    assert (lora["r"], lora["alpha"], lora["dropout"]) == (16, 32, 0.0)
    assert [m.split("_")[0] for m in lora["target_modules"]] == [
        "q", "k", "v", "o", "gate", "up", "down",
    ]  # fmt: skip
    assert train["per_device_batch_size"] * train["gradient_accumulation_steps"] == 16
    assert float(train["learning_rate"]) == 2e-4 and train["warmup_ratio"] == 0.03
    assert train["epochs"] == 2 and train["seed"] == 42
    assert cfg["model"]["max_seq_length"] == 2048 and cfg["model"]["load_in_4bit"]


@pytest.mark.parametrize(("rank", "alpha"), [(8, 16), (16, 32), (64, 128)])
def test_rank_override_keeps_scaling(rank, alpha):
    cfg = cfg_from("--rank", str(rank))
    assert (cfg["lora"]["r"], cfg["lora"]["alpha"]) == (rank, alpha)


def test_overrides():
    assert cfg_from("--rank", "8", "--lora-alpha", "32")["lora"]["alpha"] == 32
    name = "unsloth/Qwen2.5-Coder-0.5B-Instruct"
    assert cfg_from("--set", f"model.name={name}")["model"]["name"] == name
    with pytest.raises(SystemExit):
        cfg_from("--rank", "12")
    with pytest.raises(KeyError):
        cfg_from("--set", "train.lr=1")


def test_train_and_eval_schema_budgets_agree():
    from text2sql.utils import load_yaml

    ev = load_yaml(ROOT / "configs" / "eval.yaml")["data"]
    tr = cfg_from()["data"]
    assert ev["max_schema_tokens"] == tr["max_schema_tokens"]
    assert ev["sample_rows"] == tr["sample_rows"]


QWEN = {
    "0.5b": dict(hidden_size=896, intermediate_size=4864, num_hidden_layers=24,
                 num_attention_heads=14, num_key_value_heads=2),
    "1.5b": dict(hidden_size=1536, intermediate_size=8960, num_hidden_layers=28,
                 num_attention_heads=12, num_key_value_heads=2),
}  # fmt: skip


@needs_torch
@pytest.mark.parametrize(
    ("size", "rank", "lora", "base"),
    [("0.5b", 16, 8_798_208, 494_032_768), ("1.5b", 16, 18_464_768, 1_543_714_304),
     ("1.5b", 8, 9_232_384, 1_543_714_304), ("1.5b", 64, 73_859_072, 1_543_714_304)],
)  # fmt: skip
def test_lora_parameter_count_formula_matches_peft(size, rank, lora, base):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, Qwen2Config

    config = Qwen2Config(vocab_size=151936, tie_word_embeddings=True, **QWEN[size])
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
        model.tie_weights()
        peft_cfg = LoraConfig(r=rank, lora_alpha=2 * rank, task_type="CAUSAL_LM",
                              target_modules=cfg_from()["lora"]["target_modules"])  # fmt: skip
        model = get_peft_model(model, peft_cfg)
    trainable, total = model.get_nb_trainable_parameters()
    assert trainable == qwen2_lora_params(config, rank) == lora
    assert total - trainable == base


@needs_torch
def test_lora_starts_exactly_at_the_base_model():
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_config(_tiny_config(300)).eval()
    ids = torch.randint(0, 300, (1, 12))
    before = model(ids).logits.detach().clone()
    model = get_peft_model(
        model, LoraConfig(r=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    ).eval()
    assert torch.equal(before, model(ids).logits)  # B = 0, so BA = 0


def _tiny_config(vocab):
    from transformers import Qwen2Config

    return Qwen2Config(
        vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=2048,
        tie_word_embeddings=True,
    )  # fmt: skip


@needs_torch
@pytest.mark.torch
def test_trl_training_on_tiny_model(tmp_path, offline_tok):
    """Exercises the pinned TRL/transformers APIs exactly as the GPU run does."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    from text2sql.train.sft import build_trainer, check_masking

    cfg = cfg_from(
        "--set", "train.optimizer=adamw_torch", f"train.output_dir={tmp_path.as_posix()}",
        "train.epochs=2", "train.per_device_batch_size=2", "train.gradient_accumulation_steps=2",
        "train.learning_rate=0.01", "train.logging_steps=1",
    )  # fmt: skip
    convs = [
        build_messages("CREATE TABLE t(a);" * (1 + i % 3), f"q{i}", f"SELECT {i}")
        for i in range(16)
    ]
    split = tokenize_split(offline_tok, convs, 2048)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(_tiny_config(len(offline_tok)))
    model = get_peft_model(
        model,
        LoraConfig(r=4, lora_alpha=8, target_modules=cfg["lora"]["target_modules"],
                   task_type="CAUSAL_LM"),
    )  # fmt: skip
    trainer = build_trainer(cfg, model, offline_tok, split.rows[:12], split.rows[12:])
    check_masking(trainer)

    batch = next(iter(trainer.get_train_dataloader()))
    for ids, labels in zip(batch["input_ids"], batch["labels"], strict=True):
        kept = offline_tok.decode(labels[labels != -100])
        assert kept.startswith("SELECT ") and kept.endswith(";<|im_end|>")
        assert "q" in offline_tok.decode(ids)

    trainer.train()
    evals = [h["eval_loss"] for h in trainer.state.log_history if "eval_loss" in h]
    assert len(evals) == 2 and all(math.isfinite(x) for x in evals)
    assert math.isclose(trainer.state.best_metric, min(evals))
    assert evals[1] < evals[0]
    assert trainer.args.get_warmup_steps(100) == 3


@needs_torch
@pytest.mark.torch
def test_hf_generator_batches_and_orders(offline_tok):
    import torch
    from transformers import AutoModelForCausalLM

    from text2sql.infer.generate import HFGenerator

    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(_tiny_config(len(offline_tok)))
    model.generation_config.eos_token_id = offline_tok.eos_token_id
    prompts = [build_messages("CREATE TABLE t(a);" * n, f"q{n}") for n in (1, 6, 3)]
    kwargs = {"max_new_tokens": 5}
    batched = HFGenerator(model, offline_tok, batch_size=3).generate(prompts, **kwargs)
    single = HFGenerator(model, offline_tok, batch_size=1).generate(prompts, **kwargs)
    assert batched == single and [len(g) for g in batched] == [1, 1, 1]
    sampled = HFGenerator(model, offline_tok, batch_size=4).generate(
        prompts, temperature=0.7, n=2, **kwargs
    )
    assert [len(g) for g in sampled] == [2, 2, 2]


@pytest.fixture(scope="module")
def offline_tok():
    from tests.test_masking import make_offline_tokenizer

    return make_offline_tokenizer()
