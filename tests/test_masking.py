"""Label masking, checked on an offline ChatML tokenizer and, when cached, on Qwen's own."""

import os

import pytest

from text2sql.data.prompt import Shot, build_messages
from text2sql.train.masking import tokenize_completion_only, tokenize_split

pytest.importorskip("transformers")

CHATML = (
    "{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\n' + m['content'] "
    "+ '<|im_end|>\n' }}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)


def make_offline_tokenizer():
    """A byte-level tokenizer with a ChatML template; needs no network."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {ch: i for i, ch in enumerate(alphabet)}
    core = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    core.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    core.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=core, eos_token="<|im_end|>", pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_start|>"],
    )  # fmt: skip
    tok.chat_template = CHATML
    return tok


@pytest.fixture(scope="module")
def offline_tokenizer():
    return make_offline_tokenizer()


@pytest.fixture(scope="module")
def qwen_tokenizer():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-1.5B-Instruct")
    except Exception as exc:
        if os.environ.get("REQUIRE_QWEN"):
            raise
        pytest.skip(f"Qwen tokenizer unavailable: {exc}")


@pytest.fixture(params=["offline_tokenizer", "qwen_tokenizer"])
def tokenizer(request):
    return request.getfixturevalue(request.param)


SCHEMA = "CREATE TABLE singer (id INTEGER PRIMARY KEY, name TEXT);"
SQL = "SELECT count(*) FROM singer WHERE name = 'assistant'"


def test_prompt_labels_are_ignored(tokenizer):
    messages = build_messages(SCHEMA, "How many singers?", SQL)
    row = tokenize_completion_only(tokenizer, messages)
    assert len(row["input_ids"]) == len(row["labels"]) == len(row["attention_mask"])

    prompt = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True
    )
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    n = len(prompt_ids)
    assert row["input_ids"][:n] == prompt_ids  # identical to the inference prompt
    assert set(row["labels"][:n]) == {-100}
    assert -100 not in row["labels"][n:]
    assert row["labels"][n:] == row["input_ids"][n:]


def test_supervised_text_is_exactly_sql_plus_end_of_turn(tokenizer):
    row = tokenize_completion_only(tokenizer, build_messages(SCHEMA, "q?", SQL))
    kept = [t for t in row["labels"] if t != -100]
    assert tokenizer.decode(kept) == SQL + ";<|im_end|>"


def test_only_final_reply_is_supervised_with_shots(tokenizer):
    shots = [Shot("CREATE TABLE a(x);", "sq", "SELECT shot_sql", "a")]
    row = tokenize_completion_only(tokenizer, build_messages(SCHEMA, "q?", SQL, shots))
    kept = tokenizer.decode([t for t in row["labels"] if t != -100])
    assert "shot_sql" not in kept and kept.startswith("SELECT count")


def test_long_examples_are_dropped_and_counted(tokenizer):
    short = build_messages(SCHEMA, "q?", SQL)
    long = build_messages(SCHEMA * 50, "q?", SQL)
    size = len(tokenize_completion_only(tokenizer, short)["input_ids"])
    out = tokenize_split(tokenizer, [short, long, short], max_seq_length=size)
    assert len(out.rows) == 2 and out.dropped == 1 and out.max_tokens_seen > size


def test_requires_assistant_turn(tokenizer):
    with pytest.raises(ValueError):
        tokenize_completion_only(tokenizer, build_messages(SCHEMA, "q?"))
