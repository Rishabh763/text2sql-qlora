#!/usr/bin/env bash
# Download the official Spider 1.0 release (questions, parses and SQLite databases).
# Source: https://yale-lily.github.io/spider (link "Spider Dataset", a Google Drive file).
# Usage: bash scripts/download_spider.sh [target_dir]     default: data/spider
#        SPIDER_ZIP=/path/to/spider_data.zip bash scripts/download_spider.sh   (use a local zip)
set -euo pipefail

TARGET="${1:-data/spider}"
FILE_ID="1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J"
PYTHON="${PYTHON:-python}"

manual() {
  cat >&2 <<EOF

Automatic download failed (Google Drive quota or network). Do it by hand:
  1. Open https://yale-lily.github.io/spider and click "Spider Dataset"
     (or https://drive.google.com/file/d/${FILE_ID}/view).
  2. Save spider_data.zip (about 206 MB).
  3. Run: SPIDER_ZIP=/path/to/spider_data.zip bash scripts/download_spider.sh ${TARGET}
On Kaggle you can instead upload the zip as a private dataset and point SPIDER_ZIP at it.
EOF
  exit 1
}

if [ -f "$TARGET/dev.json" ] && [ -f "$TARGET/train_others.json" ] \
  && [ "$(find "$TARGET/database" -name '*.sqlite' 2>/dev/null | wc -l)" -ge 166 ]; then
  echo "Spider already present in $TARGET"
  exit 0
fi

mkdir -p "$TARGET"
ZIP="${SPIDER_ZIP:-$TARGET/spider_data.zip}"
if [ ! -f "$ZIP" ]; then
  [ -z "${SPIDER_ZIP:-}" ] || { echo "SPIDER_ZIP not found: $ZIP" >&2; exit 1; }
  "$PYTHON" -m gdown --version >/dev/null 2>&1 || "$PYTHON" -m pip install -q gdown==6.5.2 || manual
  "$PYTHON" -m gdown "$FILE_ID" -O "$ZIP" || manual
fi

# Extract with Python: portable, and skips macOS metadata and the 1 GB of test databases.
"$PYTHON" - "$ZIP" "$TARGET" <<'PY' || manual
import pathlib, sys, zipfile

zip_path, target = sys.argv[1], pathlib.Path(sys.argv[2])
prefix = "spider_data/"
count = 0
with zipfile.ZipFile(zip_path) as zf:
    for info in zf.infolist():
        name = info.filename
        if info.is_dir() or not name.startswith(prefix) or "/._" in name or ".." in name:
            continue
        rel = name[len(prefix):]
        keep = rel in {"dev.json", "dev_gold.sql", "tables.json", "train_spider.json",
                       "train_others.json", "train_gold.sql", "README.txt"}
        if rel.startswith("database/") and rel.endswith(".sqlite"):
            keep, count = True, count + 1
        if keep:
            path = target / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(zf.read(info))
print(f"extracted {count} databases to {target}")
sys.exit(0 if count >= 166 else 1)
PY

[ -n "${SPIDER_ZIP:-}" ] || rm -f "$ZIP"
echo "Done: $TARGET"
