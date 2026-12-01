"""Merge a LoRA adapter into the base model and export a Q4_K_M GGUF.

    python scripts/export_gguf.py --adapter outputs/train/adapter --output-dir outputs/gguf

Steps: (1) merge in fp16 with PEFT into the *unquantized* base weights, (2) convert to a fp16
GGUF with llama.cpp's converter, pinned to the commit that llama-cpp-python 0.3.36 bundles,
(3) quantize through llama-cpp-python, so nothing has to be compiled, (4) optionally push to
the Hub when HF_TOKEN is set. Runs on CPU (about 8 GB RAM for the 1.5B model).
"""

from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

from text2sql.utils import get_logger

logger = get_logger("export_gguf")

LLAMA_CPP_COMMIT = "0c1e57098bba43ac29e6e3b677cdceebdd22334f"
LLAMA_CPP_URL = f"https://github.com/ggml-org/llama.cpp/archive/{LLAMA_CPP_COMMIT}.tar.gz"
DEFAULT_BASE = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def merge(base: str, adapter: str | None, out_dir: Path) -> Path:
    """Merge ``adapter`` into fp16 ``base`` weights and save a plain HF model."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float16)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.save_pretrained(out_dir)
    # The base tokenizer and chat template: training rendered prompts with the same ones.
    AutoTokenizer.from_pretrained(base).save_pretrained(out_dir)
    return out_dir


def fetch_llama_cpp(cache: Path) -> Path:
    """Download the pinned llama.cpp source (only the converter is used)."""
    root = cache / f"llama.cpp-{LLAMA_CPP_COMMIT}"
    if not (root / "convert_hf_to_gguf.py").is_file():
        cache.mkdir(parents=True, exist_ok=True)
        archive = cache / "llama.cpp.tar.gz"
        logger.info("downloading %s", LLAMA_CPP_URL)
        urllib.request.urlretrieve(LLAMA_CPP_URL, archive)
        with tarfile.open(archive) as tar:
            wanted = [m for m in tar.getmembers() if _is_converter_file(m.name)]
            tar.extractall(cache, members=wanted, filter="data")
        archive.unlink()
    return root


def _is_converter_file(name: str) -> bool:
    path = name.split("/", 1)[-1]
    return path.startswith(("gguf-py/", "conversion/")) or path == "convert_hf_to_gguf.py"


def convert(model_dir: Path, llama_cpp: Path, target: Path) -> Path:
    """Convert a HF model directory to an fp16 GGUF."""
    env = {**os.environ, "PYTHONPATH": str(llama_cpp / "gguf-py"), "PYTHONUTF8": "1"}
    subprocess.run(
        [sys.executable, str(llama_cpp / "convert_hf_to_gguf.py"), str(model_dir),
         "--outfile", str(target), "--outtype", "f16"],
        check=True, env=env,
    )  # fmt: skip
    return target


def quantize(source: Path, target: Path) -> Path:
    """Quantize to Q4_K_M via llama-cpp-python's low-level API."""
    import llama_cpp

    params = llama_cpp.llama_model_quantize_default_params()
    params.ftype = llama_cpp.LLAMA_FTYPE_MOSTLY_Q4_K_M
    params.nthread = os.cpu_count() or 1
    code = llama_cpp.llama_model_quantize(
        str(source).encode(), str(target).encode(), ctypes.byref(params)
    )
    if code != 0:
        raise RuntimeError(f"llama_model_quantize failed with code {code}")
    return target


def smoke_test(path: Path) -> str:
    """Load the GGUF and answer one question, so a broken file is never published."""
    from text2sql.data.prompt import build_messages
    from text2sql.infer.generate import LlamaCppGenerator
    from text2sql.sqltext import clean_sql

    messages = build_messages("CREATE TABLE singer (id INTEGER, name TEXT);", "How many singers?")
    sql = clean_sql(LlamaCppGenerator(path, n_ctx=1024).generate([messages])[0][0])
    if "singer" not in sql.lower():
        raise RuntimeError(f"smoke test failed, model answered: {sql!r}")
    return sql


def push(path: Path, repo_name: str, private: bool) -> None:
    """Upload the GGUF to ``<user>/<repo_name>``."""
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    repo_id = repo_name if "/" in repo_name else f"{api.whoami()['name']}/{repo_name}"
    api.create_repo(repo_id, private=private, exist_ok=True)
    api.upload_file(path_or_fileobj=str(path), path_in_repo=path.name, repo_id=repo_id)
    logger.info("pushed https://huggingface.co/%s/blob/main/%s", repo_id, path.name)


def main(argv: list[str] | None = None) -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--base", default=DEFAULT_BASE)
    parser.add_argument("--adapter", help="adapter path or Hub id; omit to export the base model")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/gguf"))
    parser.add_argument("--name", default="text2sql-qwen2.5-coder-1.5b")
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache"))
    parser.add_argument("--keep-intermediate", action="store_true")
    parser.add_argument("--repo-name", help="Hub repo to push to (needs HF_TOKEN)")
    parser.add_argument("--public", action="store_true", help="make the Hub repo public")
    args = parser.parse_args(argv)
    if args.repo_name and not os.environ.get("HF_TOKEN"):
        parser.error("--repo-name needs the HF_TOKEN environment variable")

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    merged = merge(args.base, args.adapter, out / "merged")
    f16 = convert(merged, fetch_llama_cpp(args.cache_dir), out / f"{args.name}-f16.gguf")
    final = quantize(f16, out / f"{args.name}-Q4_K_M.gguf")
    logger.info("smoke test: %s", smoke_test(final))
    if not args.keep_intermediate:
        shutil.rmtree(merged)
        f16.unlink()
    logger.info("wrote %s (%.0f MB)", final, final.stat().st_size / 1e6)
    if args.repo_name:
        push(final, args.repo_name, private=not args.public)


if __name__ == "__main__":
    main()
