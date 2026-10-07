"""rag list - projects known to have an index.

Reads the global registry written by `rag index`. An entry whose index is gone
is reported as missing rather than silently dropped, since a stale registry is
itself worth seeing.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..config import REGISTRY_FILE
from ..errors import OK


def run(args) -> int:
    if not REGISTRY_FILE.is_file():
        print("no projects indexed yet")
        print("run `rag index` inside a project to register one")
        return OK

    try:
        data = json.loads(REGISTRY_FILE.read_text())
    except (OSError, ValueError):
        print(f"registry unreadable: {REGISTRY_FILE}")
        return OK

    if not data:
        print("no projects indexed yet")
        return OK

    width = max(len(v.get("name", "")) for v in data.values())
    for project, entry in sorted(data.items()):
        alive = Path(entry.get("index_path", "")).exists()
        mark = " " if alive else "!"
        print(f"{mark} {entry.get('name',''):{width}}  "
              f"{entry.get('chunks',0):>6} chunks  "
              f"{entry.get('last_indexed','')}  {project}")
    if any(not Path(v.get("index_path", "")).exists() for v in data.values()):
        print("\n! index missing (cleared or project moved)")
    return OK
