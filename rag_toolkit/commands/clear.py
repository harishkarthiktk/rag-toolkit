"""rag clear - delete this project's index."""

from __future__ import annotations

import shutil
from pathlib import Path

from .. import config
from ..errors import OK


def run(args) -> int:
    cfg = config.load(Path(args.project))
    target = cfg.index_path

    if not target.exists():
        print(f"nothing to clear: {target} does not exist")
        return OK

    if not args.yes:
        print(f"about to delete {target}")
        try:
            reply = input("type 'yes' to confirm: ").strip().lower()
        except EOFError:
            reply = ""
        if reply != "yes":
            print("aborted")
            return OK

    shutil.rmtree(target)
    print(f"deleted {target}")
    print("run: rag index   to rebuild")
    return OK
