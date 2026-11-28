"""rag init - scaffold rag.yaml and make sure .rag/ is gitignored."""

from __future__ import annotations

from pathlib import Path

from ..config import TEMPLATES, project_config_path
from ..errors import OK, RagError
from .instructions import run_for_project

GITIGNORE_ENTRY = ".rag/"


def patch_gitignore(project: Path) -> str:
    """Add .rag/ to .gitignore and verify the entry landed.

    Verification matters: an index committed by accident is repo bloat that is
    annoying to undo, and a silently failed write looks identical to success.
    """
    path = project / ".gitignore"
    existing = path.read_text() if path.is_file() else ""
    lines = [ln.strip() for ln in existing.splitlines()]
    if GITIGNORE_ENTRY in lines or ".rag" in lines:
        return "already present"

    prefix = "" if existing == "" or existing.endswith("\n") else "\n"
    path.write_text(f"{existing}{prefix}{GITIGNORE_ENTRY}\n")

    if GITIGNORE_ENTRY not in path.read_text().splitlines():
        raise RagError(f"failed to add {GITIGNORE_ENTRY} to {path}")
    return "added"


def run(args) -> int:
    project = Path(args.project).resolve()
    if not project.is_dir():
        raise RagError(f"not a directory: {project}")

    cfg_file = project_config_path(project)
    if cfg_file.exists() and not args.force:
        print(f"rag.yaml already exists at {cfg_file}")
        print("use --force to overwrite")
    else:
        template = (TEMPLATES / "rag.yaml").read_text()
        cfg_file.write_text(template.replace("{name}", project.name))
        print(f"wrote {cfg_file}")

    print(f".gitignore: {patch_gitignore(project)}")
    if args.add_instructions:
        run_for_project(project)
    print()
    print("next: edit sources.include in rag.yaml, then run: rag index")
    return OK
