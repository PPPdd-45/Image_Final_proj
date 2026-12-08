#!/usr/bin/env bash
# Download FER2025 (CC BY-NC 4.0) tars from Hugging Face and verify SHA-256.
# Usage: bash scripts/download_dataset.sh [dest_dir]
set -euo pipefail
DEST="${1:-$(dirname "$0")/../data/raw}"
mkdir -p "$DEST"
BASE="https://huggingface.co/datasets/linkyle910125/FER2025/resolve/d187cd32e658b3bf0d1ffebddb97b772043f86a8"
cat > "$DEST/SHA256SUMS" <<'SUMS'
9f5f43fd993cb9ba1065a02054404784b346427b51f4338770e5d25d413bda61  Angry.tar
58384ecdab2d1a22f8a64880e01c97d0ad50e89222c74ce1898efca09a657aeb  Disgust.tar
aecf418139b4f19b4f9cd7069a804e491b87e19c6fd1e61761a54d9261683b5f  Fear.tar
3bf96c577858dd0e54e884ad595f1ec890f98769075bd40ee7601ad27a1b105b  Happy.tar
eca095a604daebd05401d622069bdec51a83148184b4538fe3ade6bf4df2a4c0  Neutral.tar
a83eba87a7d9558ebd475e7e7bf9792fec642a126fc896c5c3808652a605c983  Sad.tar
dead38930311f9b87b423b107f6df90b512dddf8374ccd365313afcd6435e060  Surprise.tar
SUMS
for f in README.md data.json; do curl -fsSL -o "$DEST/$f" "$BASE/$f"; done
for c in Angry Disgust Fear Happy Neutral Sad Surprise; do
  echo "$BASE/$c.tar"; echo " out=$c.tar"
done > "$DEST/.urls"
cd "$DEST"
# 3 parallel resumable downloads
cat .urls | paste - - | while read -r url out; do echo "$url ${out#out=}"; done \
  | xargs -P 3 -n 2 sh -c 'curl -fL -C - --retry 5 --retry-delay 5 -s -o "$1" "$0" && echo "done $1"'
rm -f .urls
shasum -a 256 -c SHA256SUMS
