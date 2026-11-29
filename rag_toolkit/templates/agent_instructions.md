## rag: local document retrieval

This project may be indexed by `rag`, a retrieval CLI. Use it to find passages in this project's own documents (markdown, text, PDF, HTML, transcripts, source code). It returns text and citations. It does not generate answers. You write the answer from what it returns.

Invoke it with the absolute path:

```bash
~/.rag-toolkit/rag <command> [flags]
```

### When to use it

- Use `rag query` for questions about the meaning of project documents ("what did we decide about pricing").
- Use grep instead for exact tokens: function names, environment variables, config keys, error strings. Semantic search is the wrong tool for `find parseConfig`.

### Query

```bash
~/.rag-toolkit/rag query "QUESTION" --json -k 5
```

| Flag | Purpose |
|---|---|
| `--json` | stable machine-readable output; prefer this |
| `--format context` | prompt-ready block of citation headers plus text |
| `-k N` | number of hits |
| `--type T` | one or more of `text markdown vtt pdf html code`, comma-separated |
| `--source PATH` | substring match on source path |
| `--min-score F` | drop hits below this score |
| `--explain` | scores, chunk ids, resolved config |
| `--project PATH` | defaults to the current directory |

Response fields you need: `hits[].text` (the content to answer from), `hits[].display` (the citation to quote verbatim), and `stale` (true means sources changed since indexing).

### Exit codes

Branch on the exit code. Do not parse prose. Every non-zero exit prints its remedy to stderr.

| Code | Meaning | Action |
|---|---|---|
| 0 | hits returned | use them |
| 1 | error | show the error to the user |
| 2 | no `rag.yaml` | ask the user before running `rag init`; it writes config and creates a large index in the project |
| 3 | no index, but configured | run `rag index`, then retry the query once |
| 4 | config changed since indexing | run `rag index --full`, then retry once |
| 5 | no hits | report "not found" and stop |

Retry at most once per branch.

### Rules

- Answer from the returned `text` only. Do not open the source file to check a hit. The indexed text is what matters, and PDFs have no reliable text layer to re-read.
- Cite each claim with `display`, copied exactly.
- Non-empty output is not evidence of relevance. Dense retrieval always returns its nearest neighbours, even when none are relevant. Scores of about 0.59 or below on the default model usually mean a miss.
- Report a miss plainly. Do not silently reword the query, and do not fall back to grep without saying so. Suggest rephrasing, a larger `-k`, or removing filters, and let the user choose.
- If the passages do not answer the question, say so. Do not add uncited claims.
- If `stale` is true, tell the user the index may be out of date.

### Management (ask the user before running these)

```bash
~/.rag-toolkit/rag init              # scaffold rag.yaml and patch .gitignore
~/.rag-toolkit/rag init --force      # overwrite rag.yaml; confirm first
~/.rag-toolkit/rag init --add-instructions  # refresh this guidance block
~/.rag-toolkit/rag index --dry-run   # list files that would be indexed; changes nothing
~/.rag-toolkit/rag index             # incremental update
~/.rag-toolkit/rag index --full      # full rebuild; needed after a guarded config change
~/.rag-toolkit/rag status            # model, chunk count, staleness
~/.rag-toolkit/rag verify            # check that stored citations still resolve
~/.rag-toolkit/rag verify --all      # check every chunk, not a sample
~/.rag-toolkit/rag eval              # score retrieval against ./rag-eval.jsonl (--queries PATH, -k N, --json)
~/.rag-toolkit/rag list              # projects with an index
~/.rag-toolkit/rag clear --yes       # delete this project's index; confirm first
```

- Run `index --dry-run` before the first `index`. A too-low `depth` in `rag.yaml` produces an empty index with no error.
- Config fields that force `--full` when changed: `embedding_model`, `embedding_dim`, `chunker_strategy`, `chunk_size`, `chunk_size_unit`, `chunk_overlap`, `retrieval_mode`, `ann_backend`, `schema_version`.
- Run `verify` after dependency upgrades. If only PDF citations fail, run `rag index --full`.
- Commit `rag.yaml`. Never commit `.rag/`; it is a disposable index.
