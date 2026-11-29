---
name: rag-query
description: Answer questions about the current project's own documents - specs, design docs, meeting notes, transcripts, PDFs, contracts, research, changelogs - using semantic retrieval with verifiable citations. Use this when the user asks what a document says, what was decided, what the spec requires, what a meeting covered, or any "according to our docs" question, and when finding the answer would otherwise mean reading or grepping across many files. Also use when the user explicitly says "rag", "search the docs", "check the transcript", or "what do our documents say about X". Do NOT use for exact-symbol code lookups (grep is better) or for general knowledge not contained in this project's files.
---

# rag-query

Retrieve passages from this project's indexed documents, with citations.

**Retrieval only.** The CLI returns text and where it came from. It does not
generate an answer. You read the passages and answer from them.

## Command

Always the absolute path:

```bash
~/.rag-toolkit/rag query "QUESTION" --json -k 5
```

Never plain `rag`. That alias exists only in the user's interactive shell, not
in the non-interactive shell you run commands in.

Useful flags:

| Flag | Use |
|---|---|
| `--json` | anything you parse. Stable schema |
| `--format context` | prompt-ready block when feeding passages into your own reasoning |
| `-k N` | more hits. Widen to 10 before concluding something is absent |
| `--type T` | one or more of `text markdown vtt pdf html code`, comma-separated |
| `--source PATH` | substring match on the source path |
| `--explain` | scores, chunk ids, resolved config. Use when results look wrong |
| `--project PATH` | defaults to cwd |

An invalid `--type` errors and lists the valid values. It does not return zero
hits.

## When to use this instead of grep

Use retrieval for **conceptual questions over prose**: "what did we decide
about pricing", "what are the constraints on the auth rewrite", "what did the
customer say about latency". It finds meaning, not strings, and it reaches
into PDFs and transcripts that grep cannot read usefully.

Use **grep** for exact tokens: a function name, an env var, a config key, an
error string, an import. Semantic search is the wrong tool for
`find the definition of parseConfig`, and slower.

If the question mixes both, grep the identifier and query the rationale.

## Control flow

Branch on the exit code. Do not parse prose to decide what happened. Every
non-zero exit prints the remedy to stderr.

| Exit | Meaning | Do |
|---|---|---|
| 0 | hits returned | answer from them |
| 1 | error | surface it, stop |
| 2 | no `rag.yaml` in this project | **stop and ask the user** (see below) |
| 3 | configured but not indexed | run `~/.rag-toolkit/rag index`, then retry the query once |
| 4 | config drifted from the index | run `~/.rag-toolkit/rag index --full`, then retry once |
| 5 | no hits | report not-found, stop |

**Exit 2 means the project has never opted into RAG.** Indexing writes a
`rag.yaml` and a `.rag/` directory of several MB into the user's project, and
on a large tree it takes minutes. Do not do that unprompted. Say retrieval is
not set up here, offer to set it up, and let the user decide. If they agree,
hand off to the `rag-manage` skill.

**Exit 3 is different.** A `rag.yaml` exists, so the user already opted in and
the index is merely missing or was cleared. Build it and continue.

Retry at most once per branch. If the retry fails the same way, report it
rather than looping.

## Reading the results

```json
{"query":"...","project":"/abs/path","k":5,"stale":false,
 "hits":[{"chunk_id":"...","source_path":"notes.md","doc_type":"markdown",
          "score":0.746,"text":"...","display":"notes.md:302-307 § 6.3 Loader contract",
          "locator":{"line_start":302,"line_end":307,"heading":"..."}}]}
```

- **Answer from `text`.** That field is the indexed content.
- **Cite with `display`, verbatim.** It is already formatted per document type:
  line ranges for text, page numbers for PDF, timestamps for transcripts.
- **`stale: true`** means source files changed since indexing. Mention it; the
  passages may be out of date. Suggest `rag index`.

### Do not open the source file

The returned `text` is what was indexed. Re-reading the file to "check" invites
quoting something that was never in the index, and for PDFs the extracted text
cannot be reliably re-derived at all - there is no text layer to seek into.
Trust the returned text, cite the locator, move on.

The one exception: the user explicitly asks to see surrounding context. Then
read the file at the cited lines and say that is what you did.

## Judging score

On the default model, relevant hits land roughly **0.65-0.80**, and unrelated
content sits near **0.59**. The band is corpus-dependent, so treat it as a
smell test rather than a threshold.

- Top hit ~0.70 or above: answer normally.
- Top hit ~0.60-0.65: answer, but say confidence is low and name what you are
  inferring from.
- Everything clustered near 0.59: treat as a miss even though rows came back.
  Dense retrieval always returns its nearest neighbours however far away they
  are, so non-empty output is not evidence of relevance.

## When nothing useful comes back

Report it immediately. Do not silently retry with reworded queries, and do not
quietly fall back to grep - an answer the user thinks came from their documents
but actually came from a file scan is worse than no answer.

Say plainly: nothing relevant was found, here is the query that was run. Then
offer, as suggestions for the user to choose:

- rephrasing, since dense retrieval is sensitive to wording
- a larger `-k`
- dropping a `--type` or `--source` filter if one was used
- checking `~/.rag-toolkit/rag status`, in case the relevant files were never
  indexed at all

If the user asks you to try again differently, do.

## Answering

Ground every claim in a retrieved passage and attach its `display`. If the
passages do not answer the question, say so rather than filling the gap from
general knowledge. The entire value of this tool is that its answers can be
checked; an uncited assertion mixed into cited ones destroys that.
