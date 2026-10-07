#!/usr/bin/env bash
# Link the rag skills into ~/.claude/skills/ so they are available in every
# project. Matches how the other installed skills work: a symlink back to the
# source directory, so editing the repo updates the live skill.
set -euo pipefail

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
DEST="$HOME/.claude/skills"
SKILLS=(rag-query rag-manage)

mkdir -p "$DEST"

for skill in "${SKILLS[@]}"; do
  target="$SRC/$skill"
  link="$DEST/$skill"

  if [ ! -f "$target/SKILL.md" ]; then
    echo "install: missing $target/SKILL.md, skipping" >&2
    continue
  fi

  if [ -L "$link" ]; then
    current="$(readlink "$link")"
    if [ "$current" = "$target" ]; then
      echo "install: $skill already linked"
      continue
    fi
    echo "install: repointing $skill ($current -> $target)"
    ln -sfn "$target" "$link"
  elif [ -e "$link" ]; then
    echo "install: ERROR $link exists and is not a symlink. Refusing to overwrite." >&2
    echo "install: move it aside, then re-run ./skills/install.sh" >&2
    exit 1
  else
    ln -s "$target" "$link"
    echo "install: linked $skill"
  fi
done

cat <<MSG

install: done. Two skills are now available in every project:
  rag-query   ask questions of a project's documents
  rag-manage  set up and maintain the index

Start a new session (or /reload) for Claude Code to pick them up.
For other agents, point them at $SRC/AGENTS.md
MSG
