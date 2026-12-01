"""QLoRA fine-tuning with Unsloth and TRL. Needs a GPU (a free T4 is enough).

    python -m text2sql.train.sft --config configs/train.yaml
    python -m text2sql.train.sft --rank 8 --set train.output_dir=outputs/train_r8

Unsloth is imported only in :func:`load_model`, so configuration, data preparation and
trainer construction can be tested on CPU.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from text2sql.data.prompt import Message, build_messages
from text2sql.data.schema import serialize_schema
from text2sql.data.spider import SpiderExample, group_split, load_spider
from text2sql.train.masking import TokenizedSplit, tokenize_split
from text2sql.utils import apply_overrides, get_logger, load_yaml

logger = get_logger(__name__)

ABLATION_RANKS = (8, 16, 64)


def resolve_config(args: argparse.Namespace) -> dict[str, Any]:
    """Load YAML, then apply ``--set`` overrides and the rank shortcuts."""
    cfg = apply_overrides(load_yaml(args.config), args.overrides)
    lora = cfg["lora"]
    if args.rank is not None and args.rank != lora["r"]:
        # Keep the scaling alpha/r fixed, so the ablation varies capacity only.
        lora["alpha"] = lora["alpha"] * args.rank / lora["r"]
        lora["alpha"] = int(lora["alpha"]) if lora["alpha"] == int(lora["alpha"]) else lora["alpha"]
        lora["r"] = args.rank
    if args.lora_alpha is not None:
        lora["alpha"] = args.lora_alpha
    return cfg


def conversations(
    examples: Iterable[SpiderExample], cfg: dict[str, Any], tokenizer: Any
) -> Iterable[list[Message]]:
    """Yield full training conversations."""
    data = cfg["data"]
    for ex in examples:
        schema = serialize_schema(
            ex.db_path, data["sample_rows"], data["max_schema_tokens"], tokenizer
        )
        yield build_messages(schema, ex.question, ex.query)


def prepare_data(cfg: dict[str, Any], tokenizer: Any) -> tuple[TokenizedSplit, TokenizedSplit]:
    """Load Spider train, split by database, and tokenize both parts."""
    data = cfg["data"]
    examples = load_spider(
        "train", data["spider_dir"], data["source"], include_others=data["include_others"]
    )
    train, val = group_split(examples, data["val_fraction"], cfg["train"]["seed"])
    if data["limit_examples"]:
        train, val = train[: data["limit_examples"]], val[: data["limit_examples"]]
    limit = cfg["model"]["max_seq_length"]
    train_tok = tokenize_split(tokenizer, conversations(train, cfg, tokenizer), limit)
    val_tok = tokenize_split(tokenizer, conversations(val, cfg, tokenizer), limit)
    for name, split in (("train", train_tok), ("val", val_tok)):
        logger.info(
            "%s: kept %d, dropped %d over %d tokens (longest %d)",
            name, len(split.rows), split.dropped, limit, split.max_tokens_seen,
        )  # fmt: skip
    return train_tok, val_tok


def load_model(cfg: dict[str, Any]) -> tuple[Any, Any]:
    """Load the 4-bit base model and attach LoRA adapters with Unsloth."""
    from unsloth import FastLanguageModel

    model_cfg, lora = cfg["model"], cfg["lora"]
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_cfg["name"],
        max_seq_length=model_cfg["max_seq_length"],
        dtype=None,
        load_in_4bit=model_cfg["load_in_4bit"],
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora["r"],
        target_modules=lora["target_modules"],
        lora_alpha=lora["alpha"],
        lora_dropout=lora["dropout"],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=cfg["train"]["seed"],
    )
    return model, tokenizer


def mixed_precision() -> dict[str, bool]:
    """``bf16`` where the GPU really supports it (not on T4), else ``fp16``."""
    import torch

    if not torch.cuda.is_available():
        return {"bf16": False, "fp16": False}
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    return {"bf16": bf16, "fp16": not bf16}


def build_trainer(
    cfg: dict[str, Any],
    model: Any,
    tokenizer: Any,
    train_rows: list[dict[str, list[int]]],
    val_rows: list[dict[str, list[int]]],
) -> Any:
    """Create the TRL trainer on pre-tokenized rows.

    Rows already carry masked ``labels``, so TRL's dataset preparation is skipped. Packing
    and padding-free batching are disabled explicitly because recent Unsloth versions turn
    them on by default and both would bypass the masked labels or the batch size.
    """
    from datasets import Dataset
    from transformers import DataCollatorForSeq2Seq
    from trl import SFTConfig, SFTTrainer

    train = cfg["train"]
    if cfg["wandb"]["enabled"]:
        os.environ.setdefault("WANDB_PROJECT", cfg["wandb"]["project"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    args = SFTConfig(
        output_dir=str(Path(train["output_dir"]) / "checkpoints"),
        num_train_epochs=train["epochs"],
        max_steps=train["max_steps"],
        per_device_train_batch_size=train["per_device_batch_size"],
        per_device_eval_batch_size=train["per_device_batch_size"],
        gradient_accumulation_steps=train["gradient_accumulation_steps"],
        learning_rate=float(train["learning_rate"]),
        lr_scheduler_type=train["lr_scheduler"],
        warmup_steps=train["warmup_ratio"],  # transformers v5: a float in [0, 1) is a ratio
        weight_decay=train["weight_decay"],
        optim=train["optimizer"],
        logging_steps=train["logging_steps"],
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        prediction_loss_only=True,
        seed=train["seed"],
        data_seed=train["seed"],
        report_to="wandb" if cfg["wandb"]["enabled"] else "none",
        run_name=f"qlora-r{cfg['lora']['r']}",
        max_length=cfg["model"]["max_seq_length"],
        packing=False,
        padding_free=False,
        loss_type="nll",  # standard cross-entropy; also what Unsloth pins
        dataset_kwargs={"skip_prepare_dataset": True},
        remove_unused_columns=True,
        **mixed_precision(),
    )
    return SFTTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(train_rows),
        eval_dataset=Dataset.from_list(val_rows),
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer, padding=True, label_pad_token_id=-100, pad_to_multiple_of=8
        ),
    )


def check_masking(trainer: Any) -> None:
    """Fail fast if a real training batch does not mask prompt tokens."""
    batch = next(iter(trainer.get_train_dataloader()))
    labels, ids = batch["labels"], batch["input_ids"]
    kept = labels != -100
    if not bool(kept.any(dim=1).all()):
        raise RuntimeError("a training row has no supervised tokens")
    if bool(kept[:, 0].any()) or not bool((labels[kept] == ids[kept]).all()):
        raise RuntimeError("prompt tokens are not masked or labels are misaligned")


def push_to_hub(cfg: dict[str, Any], model: Any, tokenizer: Any) -> str | None:
    """Push the adapter to the Hub when HF_TOKEN is set; return the repo id."""
    token = os.environ.get("HF_TOKEN")
    if not token or not cfg["hub"]["repo_name"]:
        logger.info("HF_TOKEN or hub.repo_name not set; skipping push")
        return None
    from huggingface_hub import HfApi

    name = cfg["hub"]["repo_name"]
    repo_id = name if "/" in name else f"{HfApi(token=token).whoami()['name']}/{name}"
    model.push_to_hub(repo_id, token=token, private=cfg["hub"]["private"])
    tokenizer.push_to_hub(repo_id, token=token, private=cfg["hub"]["private"])
    logger.info("pushed adapter to https://huggingface.co/%s", repo_id)
    return repo_id


def run(cfg: dict[str, Any]) -> dict[str, Any]:
    """Train, keep the best epoch by validation loss, and save everything."""
    model, tokenizer = load_model(cfg)
    train_tok, val_tok = prepare_data(cfg, tokenizer)
    trainer = build_trainer(cfg, model, tokenizer, train_tok.rows, val_tok.rows)
    check_masking(trainer)
    result = trainer.train()

    out = Path(cfg["train"]["output_dir"])
    adapter = out / "adapter"
    model.save_pretrained(str(adapter))
    tokenizer.save_pretrained(str(adapter))
    trainable, total = model.get_nb_trainable_parameters()
    summary = {
        "trainable_params": trainable,
        "total_params": total,
        "trainable_percent": round(100 * trainable / total, 4),
        "train_examples": len(train_tok.rows),
        "val_examples": len(val_tok.rows),
        "dropped_train": train_tok.dropped,
        "dropped_val": val_tok.dropped,
        "best_val_loss": trainer.state.best_metric,
        "train_runtime_s": result.metrics.get("train_runtime"),
        "log_history": trainer.state.log_history,
        "config": cfg,
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "saved %s: %d trainable of %d parameters (%.2f%%), best val loss %s",
        adapter, trainable, total, summary["trainable_percent"], trainer.state.best_metric,
    )  # fmt: skip
    push_to_hub(cfg, model, tokenizer)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", default="configs/train.yaml")
    parser.add_argument("--rank", type=int, choices=ABLATION_RANKS, help="LoRA rank ablation")
    parser.add_argument("--lora-alpha", type=float, help="default keeps the config's alpha/r")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", dest="overrides")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Command line entry point."""
    run(resolve_config(parse_args(argv)))


if __name__ == "__main__":
    main()
