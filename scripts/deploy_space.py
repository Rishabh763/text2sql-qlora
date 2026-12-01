"""Assemble the Hugging Face Space folder and, with --push, upload it.

    python scripts/deploy_space.py                       # build build/space only
    HF_TOKEN=... python scripts/deploy_space.py --push --space text2sql-qlora \
        --model-repo <user>/<gguf repo> --model-file <file>.gguf
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

from text2sql.utils import get_logger

logger = get_logger("deploy_space")
ROOT = Path(__file__).resolve().parents[1]
IGNORE = shutil.ignore_patterns("__pycache__", "*.egg-info", "data_cache", "*.sqlite", "*.gguf")
PACKAGES = ("data", "eval", "infer", "serve")  # training code is not needed on the Space


def build(out: Path) -> Path:
    """Copy exactly the files the Space needs."""
    if out.exists():
        shutil.rmtree(out)
    package = out / "src" / "text2sql"
    package.mkdir(parents=True)
    for file in (ROOT / "src" / "text2sql").glob("*.py"):
        shutil.copy2(file, package)
    for name in PACKAGES:
        shutil.copytree(ROOT / "src" / "text2sql" / name, package / name, ignore=IGNORE)
    shutil.copytree(
        ROOT / "app" / "samples",
        out / "samples",
        ignore=shutil.ignore_patterns("__pycache__", "data"),
    )
    shutil.copy2(ROOT / "app" / "gradio_app.py", out / "app.py")
    shutil.copy2(ROOT / "app" / "README.md", out / "README.md")
    shutil.copy2(ROOT / "app" / "requirements.txt", out / "requirements.txt")
    return out


def push(folder: Path, space: str, model_repo: str, model_file: str, private: bool) -> str:
    """Create or update the Space and set its model variables."""
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    repo_id = space if "/" in space else f"{api.whoami()['name']}/{space}"
    api.create_repo(repo_id, repo_type="space", space_sdk="gradio", private=private, exist_ok=True)
    api.add_space_variable(repo_id, "MODEL_REPO", model_repo)
    api.add_space_variable(repo_id, "MODEL_FILE", model_file)
    api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type="space")
    return f"https://huggingface.co/spaces/{repo_id}"


def main(argv: list[str] | None = None) -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "space")
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--space", default="text2sql-qlora")
    parser.add_argument("--model-repo")
    parser.add_argument("--model-file")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args(argv)
    if args.push and not (args.model_repo and args.model_file and os.environ.get("HF_TOKEN")):
        parser.error("--push needs --model-repo, --model-file and HF_TOKEN")
    folder = build(args.out)
    logger.info("built %s", folder)
    if args.push:
        logger.info(
            "live at %s",
            push(folder, args.space, args.model_repo, args.model_file, args.private),
        )


if __name__ == "__main__":
    main()
