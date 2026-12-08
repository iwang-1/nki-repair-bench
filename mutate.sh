#!/bin/sh
# Writes mutants.jsonl. The container has no network and only reads this folder.
cd "$(dirname "$0")" && docker run --rm --platform linux/amd64 --network none --read-only --tmpfs /tmp \
  --cap-drop ALL -e PYTHONWARNINGS=ignore -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD:/bench:ro" -w /bench \
  nki-repair-bench python mutate.py > mutants.jsonl
