"""Assemble the static (in-browser) Hugging Face Space and, with --push, upload it.

Free Hugging Face accounts can only host static Spaces, so this demo runs the GGUF model in the
browser (wllama) and SQLite with sql.js. Nothing runs on the Space itself.

    python scripts/deploy_static_space.py                 # build build/static_space only
    python scripts/deploy_static_space.py --push          # uses your saved `hf auth login`
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from samples.download_chinook import ensure_chinook  # noqa: E402

FILES = ("index.html", "app.js", "README.md")


def build(out: Path) -> Path:
    """Copy the page, its script, the Space card and the Chinook sample database."""
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name in FILES:
        shutil.copy2(ROOT / "app" / "static" / name, out / name)
    shutil.copy2(ensure_chinook(), out / "chinook.sqlite")
    return out


def push(folder: Path, space: str, private: bool) -> str:
    """Create or update the static Space."""
    from huggingface_hub import HfApi

    api = HfApi()  # token from HF_TOKEN or the saved `hf auth login`
    repo_id = space if "/" in space else f"{api.whoami()['name']}/{space}"
    api.create_repo(repo_id, repo_type="space", space_sdk="static", private=private, exist_ok=True)
    api.upload_folder(folder_path=str(folder), repo_id=repo_id, repo_type="space")
    return f"https://huggingface.co/spaces/{repo_id}"


def main(argv: list[str] | None = None) -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "static_space")
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--space", default="text2sql-qlora")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args(argv)
    folder = build(args.out)
    print(f"built {folder}")
    if args.push:
        print(f"live at {push(folder, args.space, args.private)}")


if __name__ == "__main__":
    main()
