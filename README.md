# rag-toolkit

A portable retrieval CLI. Run it from any project; it indexes that project's
documents and answers questions about them with **citations you can check**.

Retrieval only. It returns the passages and where they came from. It does not
call an LLM and does not write prose.

```
$ rag query "how are citations verified" -k 1

[1] rag-toolkit.plan.md:302-307 § 6.3 Loader contract and `rag verify`   (0.746)
    `rag verify` enforces invariant 2 empirically: for each indexed file,
    sample chunks, resolve their locator back to the source file, and assert
    normalized containment...
```

## Where things live

Project data stays in the project. Toolkit data stays with the toolkit.

| Path | Holds | Notes |
|---|---|---|
| `<project>/rag.yaml` | what to index | commit it |
| `<project>/.rag/` | the index | gitignored, disposable |
| `~/.rag-toolkit/` | the toolkit | symlink to this repo |
| `~/.cache/rag-toolkit/` | model weights | shared by all projects |
| `~/.config/rag-toolkit/` | `defaults.yaml`, `registry.json` | user-level |

Deleting `<project>/.rag/` never touches the toolkit. Deleting the weight cache
costs a re-download and nothing else.

## Install

```bash
git clone <repo> ~/Downloads/Programs/rag-toolkit
cd ~/Downloads/Programs/rag-toolkit
./setup.sh
echo "alias rag='~/.rag-toolkit/rag'" >> ~/.zshrc
```

`setup.sh` provisions Python 3.12 via `uv` (falling back to `python3.12`/`3.10`),
installs dependencies, creates the `~/.rag-toolkit` symlink, and collapses the
duplicate OpenMP runtimes that torch and faiss both ship.

It deliberately ignores whatever `python` currently resolves to: torch wheels
are not reliably published for the newest CPython, and inheriting a 3.14
interpreter produces a venv that cannot install the dependencies.

### How the Python version is enforced

The interpreter is chosen once, at setup time. `setup.sh` bakes it into
`.venv` (check with `cat .venv/pyvenv.cfg`). After that:

- `rag` runs `.venv/bin/python` directly. It only checks that the venv exists.
  It never checks the Python version and never calls `python3.12` itself.
- Rebuilding `.venv` with a different interpreter changes the version `rag`
  uses, with no warning.
- The fallback path in `setup.sh` accepts `python3.10` when `python3.12` is
  missing. The setup comment says "pinned to 3.12", so the two disagree. Both
  versions are in the supported 3.10-3.12 range.

If you run `setup.sh` successfully, `rag` uses the 3.12 venv and needs no
further setup. Re-run `setup.sh` after moving or copying the repo, or after
deleting `.venv`.

## Use

```bash
cd ~/my-project
rag init                      # write rag.yaml, add .rag/ to .gitignore
rag init --add-instructions   # also write rag guidance into CLAUDE.md / AGENTS.md
$EDITOR rag.yaml              # set sources.include
rag index                     # build
rag query "what did we decide about pricing"
```

| Command | Does |
|---|---|
| `rag init` | scaffold `rag.yaml`, patch `.gitignore` |
| `rag init --add-instructions` | write a condensed rag guide into the project's `CLAUDE.md` and/or `AGENTS.md`. Creates `AGENTS.md` if neither exists. Re-runs replace only the `<!-- rag:begin -->` / `<!-- rag:end -->` block; everything else in those files is left alone |
| `rag init --force` | overwrite an existing `rag.yaml` with the template |
| `rag index [--full] [--dry-run]` | build or update. `--dry-run` shows the plan |
| `rag query TEXT [-k N]` | retrieve. See flags below |
| `rag eval [--queries PATH] [-k N] [--json]` | score retrieval against a golden set. See below |
| `rag status` | model, chunk count, staleness |
| `rag verify [--all]` | re-check that citations still point at the right text |
| `rag clear [--yes]` | delete this project's index |
| `rag list` | every project with an index |

`query` flags: `--json`, `--format context`, `--explain`, `--type markdown,vtt`,
`--source PATH`, `--min-score F`.

`--project PATH` works on every command except `list` and defaults to the current
directory. `rag --help` prints every command with its flags.

`rag index` prints a line per stage (scan, provider, tokenizer, model load) and shows a file-level progress bar on stderr. The model load can take a while on first run. The bar uses `tqdm`, listed in `requirements.txt`; without it the index still runs with plain output.

## Config

Precedence, highest first: CLI flags, `RAG_*` env vars, `<project>/rag.yaml`,
`~/.config/rag-toolkit/defaults.yaml`, built-in defaults.

```yaml
name: my-project
sources:
  - path: .
    depth: 3                    # see below
    include: ["*.md", "*.vtt"]
    exclude: ["**/archive/**"]
    chunker: auto               # auto | recursive | markdown_aware | code_aware
embedding:
  provider: auto              # auto | ollama | local
  ollama:
    model: nomic-embed-text
    url: http://localhost:11434
    prefixes:
      document: "search_document: "
      query: "search_query: "
  local:
    model: BAAI/bge-small-en-v1.5
chunking:
  strategy: recursive
  size: 400
  unit: tokens
  overlap: 0
index:
  path: ./.rag
retrieval:
  top_k: 5
  min_score: 0.0
crawl:
  respect_gitignore: true
  follow_symlinks: false
  max_file_mb: 50
```

**`depth` is the usual trap.** `depth: 0` indexes only files sitting directly in
`path`. `depth: N` descends N directory levels below it. Set it too low and you
get a silently empty index, so check with `rag index --dry-run` first.

`chunker: auto` picks `markdown_aware` for `.md`, `code_aware` for source files,
and `recursive` for everything else.

Env vars: `RAG_PROVIDER`, `RAG_OLLAMA_MODEL`, `RAG_OLLAMA_URL`, `RAG_LOCAL_MODEL`,
`RAG_CHUNK_SIZE`, `RAG_CHUNK_UNIT`, `RAG_CHUNK_OVERLAP`, `RAG_CHUNK_STRATEGY`,
`RAG_TOP_K`, `RAG_MIN_SCORE`, `RAG_INDEX_PATH`.

### Embedding providers

`provider: auto` prefers Ollama and falls back to `local` when Ollama is not
running or has not pulled the model. Naming `ollama` or `local` explicitly
disables the fallback, so an unavailable provider is an error instead.

**The fallback only applies while there is no index.** Vectors from different
models have different widths, 768 for `nomic-embed-text` against 384 for
`bge-small`, so once an index exists its provider is a property of the stored
vectors rather than a preference. The resolved provider is recorded in
`meta.json` and guarded: if the pinned provider is later unreachable you get an
error naming it, never a quiet switch that would mix widths and wreck
retrieval. `rag status` shows which provider an index was built with.

`local` downloads weights from the HuggingFace Hub into `~/.cache/huggingface/`.
`ollama` touches the Hub for nothing at all: weights come from Ollama and
persist until `ollama rm` rather than living in a cache.

That independence has one cost. Borrowing a HuggingFace tokenizer to count
tokens exactly would put the Hub back on the path, so under `ollama` chunk sizes
are measured as a character estimate against the model's real input ceiling.
`chunking.unit` therefore reports `chars_estimated` rather than `tokens`. The
unit is recorded in `meta.json` and guarded, so an index never disagrees with
the config about how its chunks were measured.

nomic is trained with asymmetric prefixes, applied automatically: documents are
embedded with `search_document: ` and queries with `search_query: `. Removing
them from `prefixes` costs retrieval quality without raising any error.

## Formats and citations

Every chunk carries a locator: coordinates in whatever unit the format actually
has. That is the whole point of the tool.

| Format | Extensions | Locator | Renders as |
|---|---|---|---|
| text | `.txt .text .log .rst .csv` | lines | `notes.txt:12-20` |
| markdown | `.md .markdown .mdx` | lines + heading | `mom.md:45-58 § Known Challenges` |
| vtt | `.vtt .srt` | timestamp range | `transcript.vtt @ 01:27:55-01:28:09` |
| pdf | `.pdf` | page | `spec.pdf p.7` |
| html | `.html .htm .xhtml` | block range + selector | `index.html § main > article` |
| code | `.py .js .ts .go .rs .java` and more | lines + symbol | `store.py:120-141 def search()` |

Two caveats worth knowing:

- **`code_aware` is regex-based, not a parser.** It finds common top-level
  declarations and will miss unusual ones. It is a citation aid, not a language
  index.
- **VTT merges cues before chunking.** A transcript with one short line per cue
  would otherwise produce useless six-word chunks. The merge thresholds are
  tuned by spec, not against a large real transcript; run `rag verify` on yours.

## `rag eval`

Scores retrieval against a hand-written golden set, so a tuning change becomes a
number you can compare across runs. No LLM and no network.

The set lives in `./rag-eval.jsonl` (override with `--queries PATH`), one JSON
object per line. `expect` is a snippet, or a list of snippets, that a hit must
contain:

```json
{"query": "how are citations verified", "expect": "normalized containment"}
```

It reports hit@k, recall@k, MRR and nDCG@k, then lists the queries that missed.

## `rag verify`

Not a test suite. A shipped command that re-opens your source files and checks
that each stored citation still resolves to the text it claims.

A missing citation is visibly missing. One that is off by two pages or thirty
seconds reads as perfectly normal and quietly destroys trust in every result.
That asymmetry is why this exists.

```
$ rag verify --all
verify: all chunks

  code      20/20  pass
  html       1/1   pass
  markdown  42/42  pass
  pdf        1/1   pass
  text       1/1   pass
  vtt        7/7   pass
```

Sampling is seeded from each file's hash, so a pass is reproducible and a
failure can be re-triggered. `--all` checks every chunk.

The check is **normalized containment**, not string equality: HTML strips tags
and PDF has no text layer to index into, so byte-exact round-tripping is
impossible for those formats. Containment still catches the failure that
matters, a locator pointing at the wrong place.

## The mismatch guard

Editing `chunk_size` or the model without rebuilding would leave an index that
still answers, just wrongly. So `query` compares your live config against what
the index was built with and **hard-fails**:

```
$ rag query "anything"
rag: index was built with chunk_size=400, config now says 256
rag: run: rag index --full
```

It does not warn and continue, and it does not silently rebuild. Guarded fields:
`embedding_provider`, `embedding_model`, `embedding_dim`, `chunker_strategy`,
`chunk_size`,
`chunk_size_unit`, `chunk_overlap`, `retrieval_mode`, `ann_backend`,
`schema_version`.

A source file merely being *newer* than the index is different: that is a
warning on stderr, and `status` lists the stale paths.

## Agent usage

The CLI is meant to be shelled out to. Exit codes are a stable contract, and
every non-zero exit prints the exact remedy command to stderr.

| Code | Meaning | Do |
|---|---|---|
| 0 | hits returned | use them |
| 1 | unexpected error | surface it |
| 2 | no `rag.yaml` | `rag init` |
| 3 | no index | `rag index` |
| 4 | config/index mismatch | `rag index --full` |
| 5 | no hits | report not-found; do not blindly retry |

```bash
rag query "$Q" --json -k 5
case $? in
  0) ;; 2) rag init && rag index ;; 3) rag index ;;
  4) rag index --full ;; 5) echo "nothing relevant" ;;
esac
```

`--json` schema is stable. Fields get added, never renamed or removed:

```json
{
  "query": "...", "project": "/abs/path", "k": 5, "stale": false,
  "hits": [{
    "chunk_id": "ae484c4c8cda25fb_0020",
    "source_path": "notes.md", "doc_type": "markdown",
    "score": 0.745892, "text": "...",
    "display": "notes.md:302-307 § 6.3 Loader contract",
    "locator": {"line_start": 302, "line_end": 307, "heading": "..."}
  }]
}
```

`--format context` emits a prompt-ready block instead, each hit as a citation
header over its text, ready to paste into an LLM call.

Read-only commands run with `HF_HUB_OFFLINE=1` so stderr stays clean and usable.

## Skills for coding agents

Two Claude Code skills package the operating knowledge above so an agent
working in any other project can use the toolkit on its own.

```bash
./skills/install.sh     # symlinks both into ~/.claude/skills/
```

| Skill | Covers |
|---|---|
| `rag-query` | read-only retrieval: ask a question, get passages plus citations |
| `rag-manage` | setup, init, index, status, verify, clear, list, tuning, troubleshooting |

They encode the judgment that `--help` cannot: when retrieval beats grep, how
to branch on exit codes, how to read scores, and not to re-open source files
to "check" a hit. `rag-query` auto-indexes when a `rag.yaml` already exists,
but asks first when it would be scaffolding config into a project for the
first time.

Editing the files in `skills/` updates the live skills, since the install is a
symlink. Start a new session to pick up changes.

For agents other than Claude Code, `skills/AGENTS.md` is a portable condensed
version. Nothing auto-discovers it, so point your tool at it explicitly.

To make a project's own agents aware of rag without installing skills, run
`rag init --add-instructions` in the project. It writes the same guidance into
the project's `CLAUDE.md` and/or `AGENTS.md` between marker lines. Anything you
write outside those markers is preserved. Marker lines inside a fenced code
block in your own text are treated as real markers. Re-run the command after
moving the repo only if the guidance text itself changed; the command path it
writes (`~/.rag-toolkit/rag`) does not depend on where the repo lives.

## Design notes

**One store, not two.** Chunk text, locators and vectors all live in txtai's
content store. An earlier design had a separate SQLite file as the citation
source of truth, which meant every incremental delete had to land in two files
with no transaction between them. One store deletes that bug class outright.

**Text is persisted at index time, never re-derived.** `query` opens no source
file. For PDF this is not an optimisation but a correctness requirement: there
is no text layer to seek into, reconstruction depends on the extractor version,
and a scanned PDF has no text in the file at all. Move your corpus away and
queries still work.

**Dense retrieval only.** `query` is semantic search and nothing else. BM25,
hybrid and exact match will arrive as their own subcommands rather than as a
flag that silently changes what `query` means, because results from different
algorithms under one command name are not comparable.

Dense search always returns *something* - the nearest neighbours, however far
away. Set `retrieval.min_score` to make "nothing relevant" expressible. On this
model, relevant hits score roughly 0.65-0.80 and unrelated ones around 0.59, but
that band is corpus-dependent, so the default floor is 0 (never drop anything).

**ANN backend is numpy, not faiss.** txtai 9.1's faiss backend breaks against
faiss 1.15. numpy does exact search: better recall, deterministic, no faiss on
the query path. It is a linear scan over an in-memory matrix, which is fine for
a project's documents and would want revisiting past roughly a million chunks.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `nothing to index` | `include` or `depth` too narrow | `rag index --dry-run` |
| Empty index, files exist | files are gitignored | `crawl.respect_gitignore: false` |
| exit 4 on every query | config drifted from the index | `rag index --full` |
| `verify` fails only on PDF | pymupdf upgraded since indexing | `rag index --full` |
| `setup.sh` cannot find Python | no 3.10-3.12 available | `brew install uv` |
| `OMP: Error #15` | duplicate OpenMP runtimes | re-run `./setup.sh` |
| `rag: venv missing` | `.venv` deleted, or repo moved after setup | re-run `./setup.sh` |
| `rag` fails right after copying the repo | `.venv/bin/python` symlink points to the old path | delete `.venv`, re-run `./setup.sh` |
| `setup.sh` ends before `setup: done.` | a dependency install step failed (`set -e`) | read the error above it, fix, re-run |
| First `index` or `setup` hangs or fails offline | embedding model must download on first use | run once online; later `query`/`status` run offline from the cache |
| Slow first query | model download plus load | subsequent runs reuse it; `provider: ollama` avoids the weight download |

## Not included

LLM answer synthesis. BM25/hybrid/reranking. Cross-project queries. An MCP
server. A file watcher. docx/pptx/xlsx loaders. Hosted/API embedding providers
(local Ollama is supported; OpenAI and friends are not). Query caching.
