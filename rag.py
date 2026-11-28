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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag",
        description=__doc__.split("\n\n")[1],
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    p = sub.add_parser("init", help="scaffold rag.yaml and patch .gitignore")
    _add_project(p)
    p.add_argument("--force", action="store_true", help="overwrite existing rag.yaml")
    p.add_argument("--add-instructions", action="store_true",
                   help="write rag usage guidance into CLAUDE.md / AGENTS.md (marker block)")

    p = sub.add_parser("index", help="build or update the index")
    _add_project(p)
    p.add_argument("--full", action="store_true", help="rebuild from scratch, ignore the manifest")
    p.add_argument("--dry-run", action="store_true", help="show what would change, touch nothing")

    p = sub.add_parser("query", help="dense semantic retrieval; returns text plus citations")
    p.add_argument("text", help="the query")
    _add_project(p)
    p.add_argument("-k", type=int, default=None, help="number of hits (default: config top_k)")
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

    p = sub.add_parser("status", help="model, chunk count, staleness")
    _add_project(p)

    p = sub.add_parser("eval", help="score retrieval against a golden set of queries")
    _add_project(p)
    p.add_argument("--queries", default=None, metavar="PATH",
                   help=f"golden set, JSON lines (default: ./rag-eval.jsonl)")
    p.add_argument("-k", type=int, default=None, help="hits per query (default: config top_k)")
    p.add_argument("--json", action="store_true", help="machine-readable output")

    p = sub.add_parser("verify", help="check stored citations still point at the right text")
    _add_project(p)
    p.add_argument("--all", action="store_true", help="every chunk, not a sample")

    p = sub.add_parser("clear", help="delete this project's index")
    _add_project(p)
    p.add_argument("--yes", action="store_true", help="skip confirmation")

    sub.add_parser("list", help="projects with a known index")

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
