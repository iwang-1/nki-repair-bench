#!/bin/sh
# Four variants, 7 tasks x 3 trials each: at most 336 model calls. Needs a logged-in `claude`.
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
for memory in history fresh; do
  python3 agent.py --memory "$memory" "$@"
  python3 agent.py --memory "$memory" --skill "$skill" "$@"
done
python3 report.py
