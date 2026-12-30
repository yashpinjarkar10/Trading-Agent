#!/bin/sh
# Publishes the committed backend to the Hugging Face Space that runs the live site.
# Usage: HF_TOKEN=<token with write access to the Space> hosting/push-space.sh
set -eu
: "${HF_TOKEN:?Set HF_TOKEN first}"
cd "$(dirname "$0")/.."
ref=${REF:-HEAD}
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
git archive "$ref" backend | tar -x -C "$out"
rm -rf "$out/backend/data" "$out/backend/tests" "$out/backend/Dockerfile" "$out/backend/.dockerignore"
git show "$ref":hosting/space/Dockerfile > "$out/Dockerfile"
git show "$ref":hosting/space/README.md > "$out/README.md"
uvx --from huggingface_hub hf upload "${SPACE:-yashpinjarkar10/Trading-Agent}" "$out" . \
  --repo-type space --delete '*' --commit-message "Update to $(git rev-parse --short "$ref")"
