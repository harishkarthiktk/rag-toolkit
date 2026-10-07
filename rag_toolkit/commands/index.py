"""rag index - build or update this project's index."""

from __future__ import annotations

from pathlib import Path

from .. import config
from ..core import pipeline
from ..errors import OK
from ..loaders import *  # noqa: F401,F403  registers loaders
from ..chunkers import *  # noqa: F401,F403  registers chunkers


def run(args) -> int:
    cfg = config.load(Path(args.project))

    if args.dry_run:
        _, files, part = pipeline.plan(cfg, args.full)
        print(f"project: {cfg.project}")
        print(f"matched: {len(files)} files")
        print(part.summary())
        for label, rels in (("new", part.new), ("changed", part.changed),
                            ("deleted", part.deleted)):
            for rel in rels:
                print(f"  {label:8s} {rel}")
        if not part.to_index and not part.deleted:
            print("nothing to do")
        return OK

    result = pipeline.run(cfg, full=args.full)
    part = result["partition"]

    if result["files"] == 0 and not part.deleted:
        print(f"no changes ({len(part.unchanged)} files already indexed, "
              f"{result['chunks']} chunks)")
    else:
        print(f"indexed {result['files']} files, {result['embedded']} chunks "
              f"({part.summary()})")
        print(f"total: {result['chunks']} chunks in {cfg.index_path}")
    return OK
