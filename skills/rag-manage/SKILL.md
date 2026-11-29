---
name: rag-manage
description: Set up and maintain the rag semantic-search index for a project - install the toolkit, scaffold rag.yaml, build or rebuild the index, check index status and staleness, verify that citations still resolve, tune chunking and score thresholds, list indexed projects, and clear an index. Use when the user wants to enable RAG or document search in a project, says indexing is stale or out of date, hits a config/index mismatch error, asks why search returns nothing or the wrong things, or asks to reindex, re-embed, verify citations, or remove an index. For actually asking questions of already-indexed documents, use the rag-query skill instead.
---

# rag-manage

Set up and maintain a project's `rag` index. For querying, use `rag-query`.

All commands use the absolute path `~/.rag-toolkit/rag`. The `rag` alias only
exists in the user's interactive shell, not in the shell you run commands in.

## Is the toolkit even installed?

```bash
test -x ~/.rag-toolkit/rag && echo present || echo missing
```

If missing, the repo needs `./setup.sh` run once. Do not improvise a venv.
`setup.sh` does three things that matter and are easy to get wrong:

- Pins Python **3.12 via uv**, ignoring the ambient interpreter. torch wheels
  are unreliable on the newest CPython, so inheriting a 3.14 interpreter
  produces a venv that cannot install the dependencies.
- Collapses the duplicate OpenMP runtimes that torch and faiss both vendor.
  Without it, `import txtai` aborts the process with `OMP: Error #15`.
- Creates the `~/.rag-toolkit` symlink and the `~/.cache` and `~/.config`
  directories.

If `setup.sh` reports no usable Python, the fix is `brew install uv`.

## Standing up a new project

```bash
cd <project>
~/.rag-toolkit/rag init          # writes rag.yaml, adds .rag/ to .gitignore
# edit rag.yaml  <- the step that actually matters
~/.rag-toolkit/rag index --dry-run
~/.rag-toolkit/rag index
```

`init --add-instructions` also writes rag guidance into `CLAUDE.md` /
`AGENTS.md`. `init --force` overwrites an existing `rag.yaml`, so confirm first.

**Always edit `rag.yaml` before the first index, and always `--dry-run`
first.** `init` defaults `include` to `["*.md", "*.txt"]`, which is rarely what
the project needs.

```yaml
sources:
  - path: .
    depth: 4
    include: ["*.md", "*.py", "*.pdf", "*.vtt"]
    exclude: ["**/vendor/**", "**/*.min.js"]
```

### The two traps

**`depth`.** `depth: 0` indexes only files sitting directly in `path`;
`depth: N` descends N levels below it. Too low and you get an empty index with
no error at all. This is the single most common cause of "RAG found nothing".

**gitignored files are skipped** by default. If the documents live somewhere
git ignores, set `crawl.respect_gitignore: false`.

`--dry-run` prints the exact file list and touches nothing. Use it before every
first index and after every `include`/`depth` edit.

## Keeping it current

```bash
~/.rag-toolkit/rag index         # incremental. Cheap, safe, run freely
~/.rag-toolkit/rag index --full  # rebuild from scratch
```

Incremental hashes only files whose mtime or size moved, so a no-op run on an
unchanged corpus takes a couple of seconds. It handles new, changed and deleted
files, including pruning chunks for files that disappeared.

`--full` is **required** after changing any guarded config field. A plain
`index` will not pick those up, and the next query will hard-fail.

## Exit codes

Branch on these rather than parsing output. Every non-zero exit prints its
remedy to stderr.

| Exit | Meaning | Fix |
|---|---|---|
| 0 | fine | - |
| 1 | error | read stderr |
| 2 | no `rag.yaml` | `rag init` |
| 3 | no index | `rag index` |
| 4 | config drifted from index | `rag index --full` |
| 5 | query returned nothing | not a management problem |

**Exit 4 names the offending field**, for example
`index was built with chunk_size=400, config now says 256`. Guarded fields:
`embedding_model`, `embedding_dim`, `chunker_strategy`, `chunk_size`,
`chunk_size_unit`, `chunk_overlap`, `retrieval_mode`, `ann_backend`,
`schema_version`. This is deliberate: a changed setting without a rebuild
leaves an index that still answers, just wrongly, so it fails loudly instead.

A source file merely being **newer** than the index is different and much
milder. That is a stderr warning plus a `stale` count in `status`, and queries
keep working. Fix with a plain `rag index`.

## Inspecting

```bash
~/.rag-toolkit/rag status     # model, chunk count, file count, stale count
~/.rag-toolkit/rag list       # every project with an index
~/.rag-toolkit/rag verify     # do citations still resolve
~/.rag-toolkit/rag verify --all
~/.rag-toolkit/rag eval       # score retrieval against ./rag-eval.jsonl
```

`eval` takes `--queries PATH`, `-k N` and `--json`. The golden set holds one
`{"query": "...", "expect": "snippet"}` object per line; `expect` may be a list.

**`verify` is the important one.** It re-opens the source files and checks that
each stored citation still points at the text it claims. Run it after upgrading
dependencies, after a `--full` rebuild of an important corpus, or whenever
citations look suspicious.

A missing citation is visibly missing. One that is off by two pages or thirty
seconds reads as perfectly normal and quietly destroys trust in every other
result. That asymmetry is why the command exists.

Sampling is seeded from each file's hash, so a pass is reproducible and a
failure can be re-triggered. `--all` checks every chunk.

If `verify` fails **only on PDF**, the usual cause is a pymupdf upgrade since
indexing changed text extraction. `rag index --full` fixes it.

## Tuning

**Nothing relevant should be expressible.** Dense retrieval always returns its
nearest neighbours however far away they are, so an unrelated query still gets
rows back. Set a floor:

```yaml
retrieval:
  min_score: 0.65
```

Test per-query first with `--min-score 0.65`. On the default model relevant
hits run roughly 0.65-0.80 and noise sits near 0.59, but that band shifts by
corpus. Leave it at 0 while still exploring, or borderline hits vanish silently.

**Chunk size.** `chunking.size` is in tokens, clamped to the model's 512 limit.
Smaller chunks give sharper citations and less context per hit; larger give the
reverse. Changing it requires `rag index --full`.

**Retrieval quality debugging**: `rag query "..." --explain` prints the resolved
config, chunk count, and per-hit scores and chunk ids. Start there before
changing settings.

## Destructive operations

```bash
~/.rag-toolkit/rag clear          # prompts
~/.rag-toolkit/rag clear --yes    # does not
```

`clear` deletes the project's whole `.rag/` directory. **Confirm with the user
before running it** unless they explicitly asked to delete the index. It is
recoverable only by re-indexing, which on a large corpus is minutes of work.

Never pass `--yes` on the user's behalf unless they said so.

Deleting `.rag/` never touches the toolkit or other projects. Deleting
`~/.cache/rag-toolkit/` only costs a model re-download.

## Where things live

| Path | Holds |
|---|---|
| `<project>/rag.yaml` | what to index. Commit it |
| `<project>/.rag/` | the index. Gitignored, disposable |
| `~/.rag-toolkit/` | the toolkit, a symlink to the repo |
| `~/.cache/rag-toolkit/` | model weights, shared across projects |
| `~/.config/rag-toolkit/` | `defaults.yaml`, `registry.json` |

Config precedence, highest first: CLI flags, `RAG_*` env vars,
`<project>/rag.yaml`, `~/.config/rag-toolkit/defaults.yaml`, built-in defaults.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `nothing to index` | `include` or `depth` too narrow | `rag index --dry-run` |
| Index empty, files clearly exist | files are gitignored | `crawl.respect_gitignore: false` |
| Exit 4 on every query | config drifted | `rag index --full` |
| `verify` fails only on PDF | parser upgraded since indexing | `rag index --full` |
| `unknown doc type` | `--type` needs a real value | one or more of `text markdown vtt pdf html code`, comma-separated |
| Queries return irrelevant rows | no score floor | set `retrieval.min_score` |
| `OMP: Error #15` | duplicate OpenMP runtimes | re-run `./setup.sh` |
| `setup.sh` finds no Python | no 3.10-3.12 present | `brew install uv` |
| Slow first query | model download and load | later runs hit the cache |

## Supported formats

`text` (.txt .text .log .rst .csv), `markdown` (.md .markdown .mdx),
`vtt` (.vtt .srt), `pdf`, `html` (.html .htm .xhtml), `code` (.py .js .ts .go
.rs .java and more).

Two caveats worth passing on: `code_aware` chunking is regex-based rather than
a real parser, and the VTT cue-merging thresholds were tuned by spec rather
than against a large real transcript. Run `verify` on a new transcript corpus.
