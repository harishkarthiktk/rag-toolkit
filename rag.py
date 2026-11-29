#!/usr/bin/env python
"""rag - portable retrieval CLI.

Run it from any project. Everything that project needs is written into the
project's own root (rag.yaml and .rag/). Toolkit code, model weights and user
config live outside it.

Retrieval only: `query` returns chunk text plus citations. There is no answer
synthesis, and `query` is dense semantic search and nothing else. Other match
types (BM25, hybrid, exact) will arrive as their own subcommands rather than as
flags that silently change what `query` means.
"""

from __future__ import annotations

import argparse
import logging
import sys
import textwrap
import warnings
def _quiet():
    """Keep stderr meaningful.

    The hub prints an unauthenticated-requests notice and assorted progress
    chatter on every run. An agent reads stderr to find out what went wrong,
    so library noise there is actively harmful.
    """
    warnings.filterwarnings("ignore", message=".*unauthenticated.*")
    warnings.filterwarnings("ignore", category=UserWarning, module="huggingface_hub.*")
    for name in ("huggingface_hub", "transformers", "txtai"):
        logging.getLogger(name).setLevel(logging.ERROR)


_quiet()

from rag_toolkit.errors import ERROR, OK, RagError

EPILOG = """\
exit codes (stable, for scripts and agents):
  0 ok              2 no rag.yaml -> rag init      4 config/index mismatch -> rag index --full
  1 error           3 no index    -> rag index     5 no hits
"""


def _add_project(p):
    p.add_argument("--project", default=".", metavar="PATH",
                   help="project root (default: cwd)")


COMMAND_GROUPS = (
    ("Setup", ("init", "index")),
    ("Retrieval", ("query", "eval")),
    ("Maintenance", ("status", "verify", "clear", "list")),
)

HELP_WIDTH = 80
FLAG_COLUMN = 24


def _command(sub, name: str, summary: str, *, project: bool = True) -> argparse.ArgumentParser:
    p = sub.add_parser(name, help=summary, description=summary)
    if project:
        _add_project(p)
    return p


def _invocation(action: argparse.Action) -> str:
    """'--force', '-k N', '--format {human,context}'."""
    flags = ", ".join(action.option_strings)
    if action.nargs == 0:
        return flags
    if action.choices:
        value = "{" + ",".join(map(str, action.choices)) + "}"
    else:
        value = action.metavar or action.dest.upper()
    return f"{flags} {value}"


def _row(label: str, text: str, indent: int, column: int) -> list[str]:
    """Two-column row. A label too wide for its column gets its own line."""
    first = " " * indent + label
    rest = " " * column
    lead = first.ljust(column) if len(first) < column else rest
    lines = textwrap.wrap(text, width=HELP_WIDTH, initial_indent=lead,
                          subsequent_indent=rest, break_on_hyphens=False)
    return lines if len(first) < column else [first, *lines]


def _command_block(name: str, p: argparse.ArgumentParser) -> list[str]:
    positionals = [a for a in p._actions if not a.option_strings]
    options = [a for a in p._actions
               if a.option_strings and a.dest not in ("help", "project")]
    head = " ".join([name, *(a.metavar or a.dest.upper() for a in positionals)])
    lines = _row(head, p.description, 2, 14)
    for action in options:
        lines += _row(_invocation(action), action.help or "", 6, 6 + FLAG_COLUMN)
    return lines


def render_help(commands: dict[str, argparse.ArgumentParser]) -> str:
    grouped = {n for _, names in COMMAND_GROUPS for n in names}
    # A new command left out of COMMAND_GROUPS must fail loudly, not vanish.
    if grouped != set(commands):
        raise RuntimeError(f"COMMAND_GROUPS out of sync: {grouped ^ set(commands)}")

    lines = ["usage: rag [-h] COMMAND ...", "", __doc__.split("\n\n")[1]]
    for title, names in COMMAND_GROUPS:
        lines += ["", f"{title}:"]
        for name in names:
            lines += _command_block(name, commands[name])
    without = ", ".join(n for n, p in commands.items()
                        if not any(a.dest == "project" for a in p._actions))
    lines += ["", f"--project PATH  project root (default: cwd); all commands except {without}",
              "rag COMMAND --help  help for one command", "", EPILOG.rstrip()]
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    p = _command(sub, "init", "scaffold rag.yaml and patch .gitignore")
    p.add_argument("--force", action="store_true", help="overwrite existing rag.yaml")
    p.add_argument("--add-instructions", action="store_true",
                   help="write rag usage guidance into CLAUDE.md / AGENTS.md (marker block)")

    p = _command(sub, "index", "build or update the index")
    p.add_argument("--full", action="store_true", help="rebuild from scratch, ignore the manifest")
    p.add_argument("--dry-run", action="store_true", help="show what would change, touch nothing")

    p = _command(sub, "query", "dense semantic retrieval; returns text plus citations")
    p.add_argument("text", metavar="TEXT", help="the query")
    p.add_argument("-k", type=int, default=None, metavar="N",
                   help="number of hits (default: config top_k)")
    p.add_argument("--json", action="store_true", help="machine-readable output, stable schema")
    p.add_argument("--format", choices=["human", "context"], default="human",
                   help="context = prompt-ready block for an LLM")
    p.add_argument("--explain", action="store_true", help="show scores, chunk ids and resolved config")
    p.add_argument("--type", dest="doc_types", default=None, metavar="T1,T2",
                   help="restrict to these doc types: text, markdown, vtt, "
                        "pdf, html, code")
    p.add_argument("--min-score", dest="min_score", type=float, default=None,
                   metavar="F", help="drop hits below this score (default: config)")
    p.add_argument("--source", default=None, metavar="PATH",
                   help="restrict to source paths containing this substring")

    p = _command(sub, "eval", "score retrieval against a golden set of queries")
    p.add_argument("--queries", default=None, metavar="PATH",
                   help="golden set, JSON lines (default: ./rag-eval.jsonl)")
    p.add_argument("-k", type=int, default=None, metavar="N",
                   help="hits per query (default: config top_k)")
    p.add_argument("--json", action="store_true", help="machine-readable output")

    _command(sub, "status", "model, chunk count, staleness")

    p = _command(sub, "verify", "check stored citations still point at the right text")
    p.add_argument("--all", action="store_true", help="every chunk, not a sample")

    p = _command(sub, "clear", "delete this project's index")
    p.add_argument("--yes", action="store_true", help="skip confirmation")

    _command(sub, "list", "projects with a known index", project=False)

    # Instance only: subparsers keep argparse's own help.
    parser.format_help = lambda: render_help(sub.choices)
    return parser


def dispatch(args) -> int:
    if args.command == "init":
        from rag_toolkit.commands import init
        return init.run(args)
    if args.command == "index":
        from rag_toolkit.commands import index
        return index.run(args)
    if args.command == "query":
        from rag_toolkit.commands import query
        return query.run(args)
    if args.command == "status":
        from rag_toolkit.commands import status
        return status.run(args)
    if args.command == "eval":
        from rag_toolkit.commands import eval as eval_cmd
        return eval_cmd.run(args)
    if args.command == "verify":
        from rag_toolkit.commands import verify
        return verify.run(args)
    if args.command == "clear":
        from rag_toolkit.commands import clear
        return clear.run(args)
    if args.command == "list":
        from rag_toolkit.commands import list_projects
        return list_projects.run(args)
    raise RagError(f"unknown command: {args.command}")


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return OK
    try:
        return dispatch(args)
    except RagError as exc:
        print(f"rag: {exc.message}", file=sys.stderr)
        if exc.remedy:
            print(f"rag: {exc.remedy}", file=sys.stderr)
        return exc.code
    except KeyboardInterrupt:
        return ERROR


if __name__ == "__main__":
    sys.exit(main())
