# rag - agent reference

Portable instructions for coding agents that are not Claude Code.

**No tool auto-discovers this file.** Claude Code loads `rag-query/SKILL.md`
and `rag-manage/SKILL.md` from `~/.claude/skills/`. For anything else (Cursor,
Codex, Copilot, a custom agent) you must point the agent at this document
yourself - paste it, import it into your rules file, or concatenate it into a
system prompt. It is a condensed merge of the two skills.

## What this is

`rag` is a retrieval CLI. Run inside a project, it answers questions about that
project's own documents (markdown, text, PDF, HTML, transcripts, source code)
and returns passages with citations precise enough to verify.

It is **retrieval only**. It returns text and locations. It does not call an
LLM. You generate the answer from what it returns.

## Invocation

```bash
~/.rag-toolkit/rag <command> [flags]
```

Use the absolute path. `rag` is a shell alias that does not exist in
non-interactive shells.

## Query

```bash
~/.rag-toolkit/rag query "QUESTION" --json -k 5
```

| Flag | Purpose |
|---|---|
| `--json` | stable machine-readable schema |
| `--format context` | prompt-ready block of citation headers plus text |
| `-k N` | number of hits |
| `--type T` | one or more of `text markdown vtt pdf html code`, comma-separated |
| `--source PATH` | substring match on source path |
| `--explain` | scores, chunk ids, resolved config |
| `--min-score F` | drop hits below this score |
| `--project PATH` | defaults to cwd |

Response:

```json
{"query":"...","project":"/abs/path","k":5,"stale":false,
 "hits":[{"chunk_id":"...","source_path":"notes.md","doc_type":"markdown",
          "score":0.746,"text":"...","display":"notes.md:302-307 § Loader contract",
          "locator":{"line_start":302,"line_end":307,"heading":"..."}}]}
```

Answer from `text`. Cite with `display` verbatim. `stale: true` means sources
changed since indexing, so say so.

## Exit codes

Branch on these. Never parse prose. Every non-zero exit prints its remedy to
stderr.

| Code | Meaning | Action |
|---|---|---|
| 0 | hits returned | use them |
| 1 | error | surface it |
| 2 | no `rag.yaml` | ask the user before scaffolding: it writes config and a multi-MB index into their project |
| 3 | no index, but configured | `rag index`, retry once |
| 4 | config drifted from index | `rag index --full`, retry once |
| 5 | no hits | report not-found, stop |

Retry at most once per branch.

## Rules that matter

**Do not open the source file to "check" a hit.** The returned `text` is what
was indexed. For PDFs it cannot be reliably re-derived, since there is no text
layer to seek into. Re-reading invites quoting content that was never indexed.

**Non-empty output is not evidence of relevance.** Dense retrieval always
returns its nearest neighbours however far away they are. On the default model
relevant hits score roughly 0.65-0.80 and unrelated content sits near 0.59.
Treat that as a smell test, not a threshold: if everything clusters near 0.59,
it is a miss.

**Report a miss immediately.** Do not silently retry with reworded queries and
do not quietly fall back to grep. An answer the user believes came from their
documents but actually came from a file scan is worse than no answer. Suggest
rephrasing, a larger `-k`, or dropping filters, and let the user choose.

**Never exceed the retrieved passages.** If they do not answer the question,
say so. Uncited claims mixed among cited ones destroy the point of the tool.

**Use grep instead** for exact tokens: function names, env vars, config keys,
error strings. Semantic search is the wrong tool for `find parseConfig`.

## Management

```bash
~/.rag-toolkit/rag init              # scaffold rag.yaml, patch .gitignore
~/.rag-toolkit/rag init --force      # overwrite rag.yaml. Confirm first
~/.rag-toolkit/rag init --add-instructions  # write rag guidance into CLAUDE.md / AGENTS.md
~/.rag-toolkit/rag index --dry-run   # show the file list, touch nothing
~/.rag-toolkit/rag index             # incremental, cheap, safe
~/.rag-toolkit/rag index --full      # required after any guarded config change
~/.rag-toolkit/rag status            # model, chunks, staleness
~/.rag-toolkit/rag verify [--all]    # do citations still resolve
~/.rag-toolkit/rag eval [--queries PATH] [-k N] [--json]  # score against rag-eval.jsonl
~/.rag-toolkit/rag list              # projects with an index
~/.rag-toolkit/rag clear [--yes]     # delete this project's index. Confirm first
```

Always `--dry-run` before a first index. `depth: 0` indexes only the current
directory; `depth: N` descends N levels. Too low gives an empty index with no
error, which is the most common failure.

Guarded config fields, any of which force `--full`: `embedding_model`,
`embedding_dim`, `chunker_strategy`, `chunk_size`, `chunk_size_unit`,
`chunk_overlap`, `retrieval_mode`, `ann_backend`, `schema_version`.

`verify` re-reads sources and confirms each citation still resolves. Run it
after dependency upgrades. Failure only on PDF usually means the extractor
changed; `rag index --full` fixes it.

## Data locations

| Path | Holds |
|---|---|
| `<project>/rag.yaml` | config, commit it |
| `<project>/.rag/` | index, gitignored, disposable |
| `~/.rag-toolkit/` | toolkit code |
| `~/.cache/rag-toolkit/` | model weights |
| `~/.config/rag-toolkit/` | user defaults, project registry |
