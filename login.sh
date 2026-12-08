#!/bin/sh
# One-time sign-in for the `claude` CLI that experiment.sh uses.
bin=$(command -v claude || find "$HOME/Library/Application Support/Claude/claude-code" -type f -name claude -perm +111 | sort | tail -1)
exec "$bin" auth login
