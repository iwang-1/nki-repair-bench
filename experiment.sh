#!/bin/sh
# Four settings run side by side. Each stops before exceeding CALLS model calls (default 80), so the total
# is at most 4 x CALLS. Pass agent.py options such as --tasks to narrow it. Needs a logged-in `claude`.
set -eu
cd "$(dirname "$0")"
docker build -q --load --platform linux/amd64 -t nki-repair-bench . >/dev/null
[ -d .skills ] || git clone -q --depth 1 https://github.com/aws-neuron/neuron-agentic-development.git .skills
skill=.skills/skills/neuron-nki-writing/SKILL.md
if [ -z "${CLAUDE_BIN:-}" ] && ! command -v claude >/dev/null; then
  # The desktop app ships a copy of the CLI that is not on PATH.
  CLAUDE_BIN=$(find "$HOME/Library/Application Support/Claude/claude-code" -type f -name claude -perm +111 | sort | tail -1)
  export CLAUDE_BIN
fi
out=results-v2.jsonl
prev=""
for arg in "$@"; do
  if [ "$prev" = "--out" ]; then out=$arg; fi
  case "$arg" in --out=*) out=${arg#--out=} ;; esac
  prev=$arg
done
pids=""
for memory in history fresh; do
  python3 agent.py --memory "$memory" --max-calls "${CALLS:-80}" "$@" &
  pids="$pids $!"
  python3 agent.py --memory "$memory" --skill "$skill" --max-calls "${CALLS:-80}" "$@" &
  pids="$pids $!"
done
failed=0
# A bare `wait` would report success even if a setting crashed, for example on a usage limit.
for pid in $pids; do wait "$pid" || failed=1; done
[ "$failed" = 0 ] || { echo "a setting stopped with an error; rerun to resume" >&2; exit 1; }
python3 report.py "$out"
