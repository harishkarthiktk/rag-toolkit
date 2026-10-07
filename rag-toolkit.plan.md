# rag-toolkit - Implementation Plan

Status: approved, ready for execution
Repo location: `~/Downloads/Programs/rag-toolkit/` (existing git repo, already holds this plan)
Invocation path: `~/.rag-toolkit/` , a symlink to the repo above
Scope: MVP = retrieval-only RAG CLI, reusable across projects
Author context: plan produced 2026-09-22; amended 2026-09-22 after validation review; validated against `txtai` as core dependency

---

## 0. Execution preamble (for the implementing agent)

Before writing code:

1. Invoke `/caveman` with argument `lite`.
2. Invoke `/make-to-do` to generate the atomic task list from Section 8 of this file.
3. Build in the existing repo at `~/Downloads/Programs/rag-toolkit/`. Do not create a new project directory. Create the symlink `~/.rag-toolkit -> ~/Downloads/Programs/rag-toolkit` as part of Phase 1; if a real directory already exists at `~/.rag-toolkit`, stop and report, do not overwrite.

After implementation:

4. Write `README.md` at the repo root (usage, config reference, loader table). This is a new project, so README is required, not optional.
5. Delete this plan file only after the user confirms the build is accepted.

**No tests in this build.** No pytest files, no `tests/` directory, no test framework in `requirements.txt`. Do not add them opportunistically.

`rag verify` (Section 6.3) is not a test - it is a user-facing CLI command that re-reads source files at runtime and confirms stored citations still point at the right text. It ships as a normal subcommand alongside `index` and `query`.

---

## 0.5 As-built deltas (2026-09-22)

The build is complete through Phase 7. Where the sections below differ from
what shipped, **this list wins** and the README is the user-facing truth.

| Spec said | Built | Why |
|---|---|---|
| ANN via txtai default (faiss) | `backend="numpy"`, stamped as `ann_backend` | txtai 9.1.0's faiss backend sets `nprobe` on an `IndexIDMap`; faiss 1.15.1 raises `AttributeError`. numpy is exact, deterministic, and keeps faiss off the query path |
| `--type`/`--source` are plain where clauses | where clause **plus over-fetch** | txtai applies the filter after an ANN candidate window sized from `limit`. Asking for 5 vtt hits returned 0 while 20 returned 7. Filtered queries now fetch `max(k*20, 100)` and trim |
| html locator `{line_start, line_end, selector}` | `{selector, block_start, block_end}` | Selectors are not unique and a chunk spans several block elements. `verify` caught this: the resolved region was the first node only. Block indices are a real address |
| pdf locator resolves to one page | resolves to `page..page_end` | Same defect class, caught the same way: a chunk spanning two pages resolved against only the first |
| Exit code 5 (no hits) | needed `retrieval.min_score` to be reachable | Dense search always returns nearest neighbours, so a nonsense query still scored 0.59 and returned rows. A configurable floor makes "nothing relevant" expressible. Default 0, i.e. off |
| `registry.json` write-only (Section 12) | kept, with `rag list` as its reader | It is toolkit-level state, so it belongs globally. The defect was the absent reader |
| Global state at `~/.rag-toolkit/` | `~/.cache/rag-toolkit/` (weights) and `~/.config/rag-toolkit/` (config) | `~/.rag-toolkit` is now the code symlink |
| Python unspecified | `setup.sh` pins 3.12 via `uv` | Ambient interpreter is 3.14.7; torch wheels are not dependable there |
| - | `setup.sh` dedupes OpenMP runtimes | torch and faiss each vendor `libomp.dylib`; loading both aborts the process, so `import txtai` failed outright. The usual `KMP_DUPLICATE_LIB_OK=TRUE` is documented as unsafe and is not used |
| - | read-only commands run `HF_HUB_OFFLINE=1` | The hub prints an unauthenticated-requests notice from a native extension that no Python log filter can reach. Agents read stderr; it has to stay clean |
| chunk size in tokens, tokenizer TBD | model's own `AutoTokenizer`, clamped to its 512 limit | Oversized chunks are silently truncated at embed time, which degrades retrieval with no error |

**Phase 0 (reference corpus):** resolved as dogfooding. The toolkit indexes its
own repo, and a six-format fixture corpus exercised every loader. The VTT loader
passed against a synthetic transcript only; its merge thresholds remain untuned
against a real meeting recording.

**Probe results** (Section 8's six questions) are recorded in the docstring of
`rag_toolkit/core/store.py`.

---

## 1. Validation of the approach

**Verdict: the approach is sound.** A centralized script collection is the right call. The crawl → load → chunk → embed → retrieve pipeline is genuinely project-agnostic; only the corpus and the config differ. Per-project RAG copies would mean N drifting implementations of the same code.

Three corrections were applied to the original intent:

| Original intent | Correction | Reason |
|---|---|---|
| Indexes stored inside the toolkit folder | Indexes live per-project at `./.rag/` | Code is shared and versioned; indexes are per-project, large, disposable, and must be deletable without touching the toolkit |
| Single global index | One index per project, opt-in union at query time | A single index bleeds results across unrelated corpora |
| No mention of model/index coupling | Version stamp in `.rag/meta.json`, hard-fail on mismatch | Editing `chunk_size` or the model in config without a rebuild silently returns garbage. This is the highest-severity failure mode in the design |

**Decisions locked by user (2026-09-22, first round):**

- Loaders in MVP: full set - markdown, VTT, PDF, HTML, code, plaintext
- Python env: dedicated venv inside the repo, isolated from `~/.venv_gen`
- Query output: retrieval only - ranked chunks plus citations, no LLM synthesis

**Decisions locked by user (2026-09-22, validation review):**

- Toolkit lives in the existing repo at `~/Downloads/Programs/rag-toolkit/`, reached via the `~/.rag-toolkit` symlink. Global user state moves out of `~/.rag-toolkit/` to `~/.cache/rag-toolkit/` and `~/.config/rag-toolkit/`, since that name is now the code.
- `.rag/` holds **one** store, not two. The separate `documents.db` is removed; chunk text and locators live in txtai's content store alongside the vectors. Rationale in 6.8.
- `query` returns **chunk text plus citation together**, both read from the index. No source file is opened on the query path. The locator is for human navigation and for `rag verify`, not a fetch handle.
- Retrieval is **dense-only** in MVP. BM25, hybrid, and ripgrep-style exact match are deferred, and when they arrive they arrive as **separate CLI subcommands**, not as flags that change what `query` means.

**Defects found in review and corrected in place:**

| Defect | Where fixed |
|---|---|
| Invariant 2 demanded byte-exact round-tripping, which `pdf` and `html` cannot satisfy, making Phase 6's exit criterion unreachable | 6.3, restated as normalized containment with per-loader resolution rules |
| `rag verify` sampled chunks at random, so a pass was not reproducible and a failure could not be re-triggered | 6.3, seeded from file hash, plus `--all` |
| `chunk_id` used 8 hex chars (32 bits) of the file hash, risking silent cross-document collisions | 6.1, widened to 16 |
| Acceptance gated on a named corpus path that appears nowhere in the plan, and on one specific passage ranking top-3 | Phase 0 captures the path; Section 9 demotes the ranking to a signal |
| Two stores with no transaction between them on every incremental delete | 6.6 and 6.8, collapsed to one |
| No guard on retrieval mode, the one config change txtai makes cheapest to flip | 6.5, `retrieval_mode` stamped now |
| `--explain` listed in the CLI and relied on in Risks, never defined | Phase 5 |
| `registry.json` written but read by nothing | Section 12, flagged for a Phase 1 decision |

**Cost flag on the loader decision.** Six loaders with a strict citation contract is the bulk of MVP effort - roughly 55% of the build. Section 8 therefore tiers them: T1 (`text`, `markdown`, `vtt`) then T2 (`pdf`, `html`, `code`). The toolkit is usable and shippable after T1. If the token budget runs short, stop after T1 and report rather than shipping six half-instrumented loaders. PDF is the single most expensive loader, because page and character-offset fidelity is what makes its citations worth anything.

---

## 2. Architecture

Three separate locations, deliberately:

```
~/Downloads/Programs/rag-toolkit/   code + its own venv. Git repo. Never holds corpus data.
  └── reached as ~/.rag-toolkit/    symlink, so the invocation path is short and stable
~/.cache/rag-toolkit/               model weights (HF_HOME target). Large, regenerable.
~/.config/rag-toolkit/              defaults.yaml + registry.json. Small, user-owned.
<project>/.rag/                     per-project index. Gitignored. Disposable.
```

Global state is split across cache and config rather than pooled in one directory because the two have opposite properties: weights are hundreds of MB and safe to delete, config is bytes and must not be. Keeping them apart means "reclaim disk" never risks the registry.

Invocation model: **direct script call, no installation, no `pip install -e`, no Python API as a supported surface.** The entry point is `~/.rag-toolkit/rag` , a shell wrapper that activates the toolkit venv and execs `rag.py`. A Python module layout still exists internally (imports need it), but `api.py` is not a documented surface and should not be designed for external consumers.

Rationale for the wrapper over a bare `.py`: the toolkit needs its own venv (torch, transformers), and external projects must not have to know or activate it. The wrapper makes `~/.rag-toolkit/rag index` work from any cwd, under any project's venv, with zero setup.

The wrapper must resolve its own real path (the symlink target) before activating the venv, so that `.venv/` is found in the repo regardless of which of the two paths was used to invoke it.

---

## 3. Folder structure

```
~/Downloads/Programs/rag-toolkit/          # invoked as ~/.rag-toolkit/
├── rag                          # executable shell wrapper (chmod +x)
├── rag.py                       # argparse entry, dispatches subcommands
├── requirements.txt             # pinned: txtai==<pin>, pyyaml, pymupdf, beautifulsoup4
├── setup.sh                     # creates .venv, pip installs, chmod +x rag
├── README.md
├── .gitignore                   # .venv/, __pycache__/
├── .venv/                       # created by setup.sh, gitignored
└── rag_toolkit/
    ├── __init__.py
    ├── config.py                # Config dataclass, YAML load, precedence merge
    ├── registry.py              # decorator registries for loaders + chunkers
    ├── commands/
    │   ├── init.py              # scaffold rag.yaml, patch .gitignore
    │   ├── index.py             # run pipeline
    │   ├── query.py             # retrieve + format citations
    │   ├── status.py            # counts, staleness, model stamp
    │   ├── verify.py            # loader citation contract check
    │   └── clear.py             # rm -rf .rag/ with confirmation
    ├── core/
    │   ├── models.py            # Document, Chunk, Citation, IndexMeta dataclasses
    │   ├── crawler.py           # depth-limited walk, glob + gitignore filter
    │   ├── pipeline.py          # crawl → load → chunk → embed → persist
    │   ├── manifest.py          # file hash → chunk ids, incremental diff
    │   └── store.py             # ALL txtai calls isolated here
    ├── loaders/
    │   ├── base.py              # Loader protocol + extension registry
    │   ├── text.py              # .txt
    │   ├── markdown.py          # .md, heading-aware metadata
    │   ├── vtt.py               # .vtt, cue merging + timestamp ranges
    │   ├── pdf.py               # .pdf via pymupdf, page + char offsets
    │   ├── html.py              # .html via beautifulsoup4
    │   └── code.py              # .py .js .ts .go etc, symbol-aware
    ├── chunkers/
    │   ├── base.py
    │   ├── recursive.py         # default, separator cascade
    │   ├── markdown_aware.py    # split at headings, fall back to recursive
    │   └── code_aware.py        # split at top-level defs
    └── citations/
        └── formatter.py         # per-doc-type citation rendering

~/.config/rag-toolkit/
├── defaults.yaml                # global fallback config
└── registry.json                # {project_path: {index_path, last_indexed, chunks}}

~/.cache/rag-toolkit/            # HF_HOME target, one copy of weights for all projects

<project>/
├── rag.yaml
└── .rag/
    ├── index/                   # txtai: vectors AND content store (text + locator)
    ├── manifest.json            # path → {sha256, mtime, size, chunk_ids}
    └── meta.json                # model, dim, chunker, sizes, retrieval_mode, schema_version
```

Set `HF_HOME=~/.cache/rag-toolkit` inside the `rag` wrapper so embedding weights are downloaded once and shared by every project.

Note the absence of `documents.db`. See 6.8.

---

## 4. CLI surface

```bash
~/.rag-toolkit/rag setup                     # one-time: build venv, install deps, create symlink
~/.rag-toolkit/rag init [--project .]        # scaffold rag.yaml + .gitignore entry
~/.rag-toolkit/rag index [--project .] [--full] [--dry-run]
~/.rag-toolkit/rag query "text" [--project .] [-k 5] [--json] [--explain]
                                             [--type md,vtt] [--source PATH]
~/.rag-toolkit/rag status [--project .]
~/.rag-toolkit/rag verify [--project .] [--all]
~/.rag-toolkit/rag clear [--project .] [--yes]
```

`--project` defaults to cwd. Every command resolves it to an absolute path first and fails fast if there is no `rag.yaml` (except `init` and `setup`).

`query` is **dense semantic retrieval, and only that.** When BM25, hybrid, or exact match arrive they get their own subcommands (`rag keyword`, `rag hybrid`, or similar). Do not add a `--mode` flag to `query`. Reason: a flag that silently changes the retrieval algorithm behind the same command makes results non-comparable across invocations and makes the 6.5 mismatch guard ambiguous about what the index was built for.

`query` output per hit is the **chunk text plus its rendered citation**, both read from the index. No source file is opened. `--json` emits the full `Citation` record including the raw `locator` dict, for programmatic consumers.

Config precedence, highest first: CLI flags → `RAG_*` env vars → `<project>/rag.yaml` → `~/.config/rag-toolkit/defaults.yaml` → hardcoded defaults.

Suggested user alias, documented in README but not created by the toolkit:

```bash
alias rag='~/.rag-toolkit/rag'
```

---

## 5. Config schema (`rag.yaml`)

```yaml
name: zia-chat-meeting            # label only, used in cross-project output
sources:
  - path: .                       # relative to project root
    depth: 1                      # 0 = this dir only; N = N levels below
    include: ["*.md", "*.vtt"]
    exclude: ["**/archive/**"]
    chunker: auto                 # auto | recursive | markdown_aware | code_aware
embedding:
  provider: local                 # local only in MVP
  model: BAAI/bge-small-en-v1.5   # 384-dim, fast on Apple Silicon
chunking:
  strategy: recursive
  size: 400                       # tokens
  overlap: 0                      # 0 in MVP, see Section 7
index:
  path: ./.rag
retrieval:
  top_k: 5
crawl:
  respect_gitignore: true
  follow_symlinks: false
  max_file_mb: 50
```

`depth` semantics must be stated in README and asserted in code: `depth: 0` indexes only files directly in `path`; `depth: N` descends N directory levels below `path`. Ambiguity here is a common source of silently-empty indexes.

`chunker: auto` resolves by extension: `.md` → `markdown_aware`, code extensions → `code_aware`, everything else → `recursive`.

---

## 6. Core contracts

### 6.1 Dataclasses (`core/models.py`)

```python
@dataclass
class Document:
    source_path: str          # relative to project root
    content: str              # extracted plaintext
    doc_type: str             # "markdown" | "vtt" | "pdf" | ...
    file_sha256: str
    spans: list[Span]         # ordered, contiguous, covers content

@dataclass
class Span:
    """Maps a character range in Document.content back to the source file."""
    char_start: int
    char_end: int
    locator: dict             # doc-type specific, see 6.2

@dataclass
class Chunk:
    chunk_id: str             # f"{sha256[:16]}_{ordinal:04d}" - stable, content-derived
    source_path: str
    doc_type: str
    text: str
    char_start: int
    char_end: int
    locator: dict             # merged locators of overlapping spans
    file_sha256: str

@dataclass
class Citation:
    chunk_id: str
    source_path: str
    score: float
    text: str
    display: str              # rendered by citations/formatter.py
```

`chunk_id` derives from file hash plus ordinal, never from a counter or uuid. Re-indexing an unchanged file must produce identical chunk ids, otherwise incremental indexing cannot detect no-ops.

The hash prefix is **16 hex characters, not 8**. Eight is 32 bits, where collisions become non-trivial in the low tens of thousands of files, and a collision silently merges two unrelated documents' chunks under shared ids. Sixteen makes that impossible at any corpus size this toolkit will see, at a cost of eight bytes per chunk.

### 6.2 Locator shapes per doc type

Every loader must emit a locator. This is the whole point of the toolkit; a chunk without a locator is not citable.

| doc_type | locator | rendered citation |
|---|---|---|
| `text` | `{"line_start": int, "line_end": int}` | `notes.txt:12-20` |
| `markdown` | `{"line_start": int, "line_end": int, "heading": str}` | `mom.md:45-58 § Known Challenges` |
| `vtt` | `{"ts_start": "HH:MM:SS.mmm", "ts_end": "...", "cue_start": int, "cue_end": int}` | `transcript.vtt @ 01:27:55-01:28:09` |
| `pdf` | `{"page": int, "page_char_start": int, "page_char_end": int}` | `spec.pdf p.7` |
| `html` | `{"line_start": int, "line_end": int, "selector": str}` | `index.html § main > article` |
| `code` | `{"line_start": int, "line_end": int, "symbol": str}` | `store.py:88-130 def upsert()` |

### 6.3 Loader contract and `rag verify`

Every loader satisfies:

```python
def load(path: Path) -> Document: ...
```

with these invariants:

1. `spans` are ordered, non-overlapping, and contiguous over `[0, len(content))`. Note this covers the **extracted** content, not the source bytes; dropped material (VTT's `WEBVTT` header, HTML tags, PDF layout) is simply never part of `content`.
2. **Normalized-form locatability.** For any `Span`, `content[span.char_start:span.char_end]`, after normalization, is findable within the region that `span.locator` resolves to in the source file. Normalization = collapse all whitespace runs to a single space, strip leading and trailing whitespace, casefold.
3. `load()` is pure - same bytes in, same `Document` out, no timestamps or random ids.

**Why invariant 2 is a containment check and not string equality.** Byte-exact round-tripping is achievable for `text`, `markdown`, and `code`, where the extracted string is a literal slice of the file. It is *not* achievable for `html`, `pdf`, or any format where extraction is lossy and transformative: HTML strips tags and collapses whitespace, and PDF has no source text offsets at all, only positioned glyph runs whose reading order is reconstructed heuristically. An equality-based invariant would be unsatisfiable for two of the six MVP loaders, which would make Phase 6's exit criterion impossible to meet. Containment after normalization is the strongest contract that all six can actually honour, and it still catches the failure that matters: a locator pointing at the wrong page, line range, or timestamp.

Each loader must state, in a module docstring, what "the region the locator resolves to" means for it:

| doc_type | locator resolves to |
|---|---|
| `text`, `markdown`, `code` | the source file's lines `line_start..line_end` inclusive |
| `vtt` | the concatenated text of all cues whose timestamps fall within `ts_start..ts_end` |
| `pdf` | the full extracted text of `page`, re-extracted with the same pymupdf version |
| `html` | the `.get_text()` output of the node matched by `selector` |

`rag verify` enforces invariant 2 empirically: for each indexed file, sample chunks, resolve their locator back to the source file, and assert normalized containment. Report per-loader pass/fail with the offending `chunk_id` and both strings on failure. This is the guard that prevents the failure mode where citations look plausible but point at the wrong place.

**Sampling must be deterministic.** Seed the sampler from the file's `sha256` and take three chunks per file, so a given index always verifies the same chunks and a pass is reproducible. Random sampling would mean a green run tells you nothing durable and a flaky failure cannot be re-triggered. `--all` verifies every chunk, for use before trusting a corpus.

`verify` is the one command that deliberately re-opens and re-parses source files. That is acceptable precisely because it is off the query path and user-invoked. For PDF it re-runs extraction, so a pymupdf version change between `index` and `verify` can legitimately fail the check; the error message should name that as a possible cause.

### 6.4 VTT loader - specific requirement

The target corpus (`transcript.vtt`, ~6700 lines) has **one short line per cue and no speaker labels**. Chunking raw cues yields useless 6-word chunks, and speaker-turn chunking is unavailable.

Required behaviour:

1. Parse cues into `(ts_start, ts_end, text)` triples.
2. Merge consecutive cues into paragraphs until ~400 tokens, breaking preferentially at sentence boundaries (`.`, `?`) and at gaps greater than 2.0s between `ts_end` and the next `ts_start`.
3. Record `ts_start` of the first cue and `ts_end` of the last cue in the merged block as the locator range.
4. Drop the literal `WEBVTT` header and any cue whose text is a bare placeholder such as `speaker`.

Without step 2 the index is unusable, so treat cue merging as part of the loader, not the chunker.

### 6.5 `meta.json` and the mismatch guard

```json
{
  "schema_version": 1,
  "embedding_model": "BAAI/bge-small-en-v1.5",
  "embedding_dim": 384,
  "chunker_strategy": "recursive",
  "chunk_size": 400,
  "chunk_size_unit": "tokens",
  "chunk_overlap": 0,
  "retrieval_mode": "dense",
  "indexed_at": "2026-09-22T10:14:03Z",
  "toolkit_commit": "abc1234"
}
```

On every `query`, compare the live resolved config against `meta.json`. On any mismatch of `embedding_model`, `embedding_dim`, `chunker_strategy`, `chunk_size`, `chunk_size_unit`, `chunk_overlap`, `retrieval_mode`, or `schema_version`: **exit non-zero with a message naming the changed field and instructing `rag index --full`.** Do not warn and continue. Do not auto-rebuild, since a silent 20-minute reindex on a query is worse than an error.

`retrieval_mode` is stamped as `"dense"` and guarded **now**, before any alternative mode exists. Reason: txtai supports sparse and hybrid retrieval natively, so adding BM25 later is a construction-flag change, which makes it exactly the kind of cheap edit someone makes without reindexing. An index built dense and queried hybrid returns wrong results with no error. The guard costs one field today and prevents a silent-wrong-answer class of bug the day the feature lands. Same reasoning as `chunk_size`: put the guard in before the capability.

`chunk_size_unit` is stamped for the same reason, and resolves the Section 12 tokenizer question either way: whichever unit is chosen, switching it invalidates the index and must hard-fail.

### 6.6 Incremental indexing (`core/manifest.py`)

```json
{
  "transcript.vtt": {
    "sha256": "...", "mtime": 1758..., "size": 214900,
    "chunk_ids": ["a1b2c3d4e5f60718_0000", "a1b2c3d4e5f60718_0001"]
  }
}
```

Index algorithm:

1. Crawl to get the current file set.
2. For each file, cheap prefilter on `(mtime, size)`; hash only when those differ.
3. Partition into unchanged / changed / new / deleted (deleted = manifest keys absent from crawl).
4. Delete chunks for changed and deleted files via a single `store.delete(chunk_ids)` call, which removes vectors and content together.
5. Load, chunk, and embed only changed and new files.
6. Rewrite manifest, update `~/.config/rag-toolkit/registry.json`.

`--full` skips the manifest entirely and rebuilds. `--dry-run` prints the partition from step 3 and exits without touching the index.

Step 4 was previously specified as two deletes across two files with no transaction spanning them. That is now one call. See 6.8.

### 6.7 Staleness reporting

`rag status` and `rag query` both check whether any source file's mtime is newer than `meta.indexed_at`. `status` reports the count and lists up to five paths; `query` prints a single-line warning to stderr and proceeds. Stale-but-usable differs from mismatched-and-wrong: the former warns, the latter hard-fails.

### 6.8 Single store, and why text must be persisted

`.rag/` holds one store. txtai's content store keeps chunk text and metadata alongside the vectors, so `search()` returns id, text, score, and the citation fields in one record. The previously-specified `documents.db` is removed.

**Why one store rather than two.** With two, every incremental delete and every `--full` rebuild has to land in both files with no transaction spanning them. A crash or bug between the two leaves vectors whose text is gone, or text whose vectors are gone, and `rag verify` would not catch it, because verify checks locator-against-source, not store-against-store. Collapsing to one store deletes that entire bug class rather than mitigating it.

**What this costs.** The Section 10 mitigation claiming a swap to `sqlite-vec` touches only `core/store.py` gets weaker, since the citation schema is now shaped by txtai's content store. Accepted deliberately: a migration that may never happen is worth less than a consistency guarantee on every single index run. The isolation rule still holds - all txtai calls stay in `core/store.py`, so a swap is bounded even if no longer trivial.

**Why text must be persisted at all.** Storing only pointers and re-reading the source at query time is viable for plaintext formats, where `line 45` is a cheap, stable, exact address. It is not viable in general. PDF is a page-description format with no text layer addressing; reconstructing the indexed string means re-running the extractor and hoping reading-order heuristics resolve identically, and for scanned PDFs the text exists nowhere but the index. docx is fragmented across XML runs with the same problem. Since the toolkit must serve all six formats uniformly, extracted text is persisted at index time for every format, and the query path never opens a source file.

This matches standard practice: mainstream RAG stacks return passage text and source metadata together from the index, and where a second retrieval step exists (small-to-big, parent expansion), it hydrates from the index's own store, not from the original document.

---

## 7. Chunking defaults and rationale

- Size 400 tokens, roughly 1500–2000 characters.
- Overlap 0 by default. Overlap improves retrieval recall marginally but does nothing for citation precision, and it doubles the ambiguity of "which chunk does this sentence come from". Expose it in config; leave it at 0.
- Recursive separator cascade: `["\n\n", "\n", ". ", " "]`.
- `markdown_aware` splits at ATX headings first, then applies recursive within each section, and carries the nearest enclosing heading into the locator.
- `code_aware` splits at top-level `def`/`class`/`func` boundaries by regex - not a real parser, and the README should say so.

Deliberately out of scope for MVP: semantic chunking, embedding-similarity-based split points. They add a model call per document and are not justified before retrieval quality has been measured.

---

## 8. Build phases

Each phase ends in a working state. Do not begin a phase until the previous one runs.

**Phase 0 - reference corpus**
Ask the user for the absolute path to the reference corpus (referred to below as `$CORPUS`, the folder containing the meeting `.md` and `transcript.vtt`). Record it here in the plan. Every later phase gates on it, and it is not derivable from this document.

**Phase 1 - skeleton and config**
`setup.sh`, `rag` wrapper (with symlink-aware path resolution), `rag.py` argparse dispatch, `config.py` with precedence merge, `registry.py`, `commands/init.py`, `~/.config/rag-toolkit/defaults.yaml`, and the `~/.rag-toolkit` symlink.
Done when: `rag setup` builds the venv and creates the symlink, `~/.rag-toolkit/rag init` writes a valid `rag.yaml` and patches `.gitignore`, and the wrapper works invoked through both the symlink and the real path.

**Phase 2 - crawler**
`core/crawler.py`: depth-limited walk, include/exclude globs, gitignore support, symlink and size guards.
Done when: `rag index --dry-run` in `$CORPUS` lists exactly the intended files (the `.md` and the `.vtt`, nothing else).

**Phase 3 - loaders T1**
`loaders/base.py`, `text.py`, `markdown.py`, `vtt.py` including cue merging per 6.4.
Done when: each loader returns a `Document` whose spans satisfy the 6.3 invariants, including the per-loader "locator resolves to" docstring.

**Phase 4 - txtai probe, then chunkers, store, index pipeline**

Phase 4 opens with a **verification probe before any store code is written.** Pin the txtai version in `requirements.txt`, install it, and run a throwaway script against the installed package to answer:

1. The exact kwarg or config key that enables the content store.
2. Whether arbitrary extra document fields are stored and returned by `search()`, and specifically whether a **nested dict** (`locator`) survives round-trip or must be JSON-serialized into a single column.
3. Whether **string ids** are accepted, since `chunk_id` is `{hash}_{ordinal}`.
4. Whether metadata fields are **filterable** in txtai's SQL-like query form, or only returnable. This decides whether `--type` and `--source` are a where clause or post-filtering. Post-filtering a top-k silently returns fewer than k, so if filtering is unsupported the query must over-fetch and the plan must say so.
5. What `save()` writes into the target directory, so the `.rag/index/` layout and `rag clear` are accurate.
6. The embedding dimension, read from an actual probe vector rather than assumed, then written to `meta.json`.

Record the six answers in the README or a comment block in `core/store.py`. Only then write:
`chunkers/recursive.py`, `chunkers/markdown_aware.py`, `core/store.py` (all txtai isolated here), `core/pipeline.py`, `core/manifest.py`, `commands/index.py`, `meta.json` writing.
Done when: `rag index` in `$CORPUS` produces a populated `.rag/`, and a second `rag index` reports zero changed files.

**Phase 5 - query, status, verify, clear**
`commands/query.py` with `--json`, `--explain`, `--type`, `--source`; `citations/formatter.py`; `commands/status.py`; `commands/verify.py` with deterministic sampling and `--all`; `commands/clear.py`; the 6.5 mismatch guard.
Done when: `rag query "who is this system for"` returns chunk text plus rendered citations, at least one hit is judged relevant by the user, and editing `chunk_size` in `rag.yaml` makes the next query hard-fail naming that field.

`--explain` output is defined as: the resolved config actually used, the number of candidates considered, and per hit the raw score, the `chunk_id`, the source path, and the chunker that produced it. It exists for debugging retrieval, so it prints what would otherwise require reading the index by hand.

**Phase 6 - loaders T2**
`loaders/pdf.py` (pymupdf, page plus char offsets), `loaders/html.py`, `loaders/code.py`, `chunkers/code_aware.py`.
Done when: `rag verify` passes for all six loaders.

**Phase 7 - README**
Usage, full config reference, loader/locator table, depth semantics, mismatch-guard explanation, troubleshooting.

Approximate scope, in Opus tokens including thinking overhead: Phases 1–5 (usable toolkit) ~180–260k. Phase 6 ~120–170k, of which PDF is the largest share. Phase 7 ~20k. Total ~320–450k. If the budget tightens, stop cleanly after Phase 5 and report - the toolkit is genuinely useful at that point.

---

## 9. Acceptance criteria

The build is accepted when, from `$CORPUS` (captured in Phase 0):

```bash
rag init
rag index
rag query "who is this system for" -k 3
```

returns three hits, **each rendered as chunk text plus a citation** carrying source path and timestamp or line range, and the user judges at least one hit relevant to the question. (The original criterion named a specific `01:27:41`-`01:28:09` region. That is retained below as a **non-blocking signal**, not a pass condition: no retrieval system can be contractually required to rank one specific passage top-3, and a build that is correct in every other respect should not fail on ranking taste.)

Signal, not gate: the `01:27:41`-`01:28:09` transcript region appearing in the top 3 is good evidence the VTT cue merging in 6.4 worked. If it does not appear, inspect with `--explain` before concluding anything is broken.

Hard criteria:

- `rag index` run twice reports zero re-embedded files on the second run.
- `rag status` reports the model, chunk count, and zero stale files.
- `rag verify` passes for every loader used, and passes **identically on a re-run** (determinism check).
- Changing `chunk_size` in `rag.yaml` makes `rag query` exit non-zero naming that field.
- Changing `embedding_model` likewise. Same for a hand-edited `retrieval_mode` in `meta.json`.
- `.rag/` is present in the project `.gitignore`, and contains no `documents.db`.
- `rag query` opens no source file. Verifiable by running a query with the corpus directory temporarily renamed: it must still return text and citations, with at most the 6.7 staleness warning.
- Nothing was written inside the toolkit repo other than code and `.venv/`. Model weights are in `~/.cache/rag-toolkit/`.
- `rag` works invoked via `~/.rag-toolkit/rag` and via the real repo path.

---

## 10. Risks

| Risk | Severity | Mitigation |
|---|---|---|
| Config edited without reindex, index silently wrong | High | `meta.json` stamp, hard-fail on query (6.5) |
| PDF extraction loses page/offset, citations point nowhere | High | Locator contract plus `rag verify` round-trip (6.3) |
| VTT chunks too small to retrieve against | High | Cue merging inside the loader, not the chunker (6.4) |
| Six loaders overrun the budget | Medium | T1/T2 tiering; ship after Phase 5 if needed |
| `.rag/` committed, repo bloat | Medium | `rag init` patches `.gitignore` and verifies the entry landed |
| txtai API differs from assumptions in 6.x | High | Six-item probe at the head of Phase 4, before `core/store.py` exists (Section 8) |
| txtai API churn on upgrade | Medium | Pin exact version in `requirements.txt`; confine all txtai calls to `core/store.py`. Note 6.8 weakens the sqlite-vec escape hatch by design |
| Vectors and citations desync on incremental delete | Eliminated | Single store, one `delete()` call (6.8). Was High under the two-store design |
| Citations unverifiable for lossy formats (pdf, html) | High | Invariant 2 restated as normalized containment, with per-loader resolution rules (6.3) |
| BM25 added later, old dense index queried as hybrid | Medium | `retrieval_mode` stamped and guarded now; new modes ship as separate subcommands, not flags on `query` |
| torch/transformers pollute `~/.venv_gen` | Medium | Dedicated `.venv` inside the toolkit repo, per user decision |
| Model weights duplicated per project | Low | `HF_HOME=~/.cache/rag-toolkit` exported by the `rag` wrapper |
| `~/.rag-toolkit` symlink broken or repo moved | Low | `rag setup` recreates it; wrapper resolves its real path before activating the venv |
| Retrieval quality plateaus with no diagnostics | Medium | `--explain` ships in Phase 5, not deferred; debuggability before accuracy |
| Scope creep into answer generation | Medium | MVP is retrieval-only by explicit decision; synthesis is a later phase |

---

## 11. Explicitly deferred

Not in this build. Do not implement opportunistically.

- LLM answer synthesis with inline citations
- BM25, hybrid dense-plus-sparse, reciprocal rank fusion, rerankers, and ripgrep-style exact match. When these land they land as **separate subcommands**, never as a mode flag on `query`. txtai supports sparse and hybrid natively, so this is a cheap deferral rather than debt, which is exactly why the `retrieval_mode` guard goes in now (6.5)
- Small-to-big / parent-window expansion of retrieved chunks
- PDF bounding-box locators for visual highlight. pymupdf can supply rectangles at extraction time; capturing them later means a full reindex, so note this if a viewer is ever planned
- Cross-project union queries (`--project A --project B`)
- MCP server exposing `rag_query` to Claude Code natively - highest-value item of the next phase
- File watcher and auto-reindex
- docx / pptx / xlsx / ipynb loaders
- API-based embedding providers (Voyage, OpenAI)
- Query result caching

---

## 12. Uncertainty flagged

- The exact current `txtai` release and whether its `Embeddings` API matches the shape assumed in 6.x and 6.8 is **unverified**. Everything stated about the content store, string ids, extra document fields, and SQL-style metadata filtering is from memory and must be confirmed by the Phase 4 probe before `core/store.py` is written. If the probe contradicts 6.8, the two-store design returns and 6.8 must be rewritten rather than worked around.
- `BAAI/bge-small-en-v1.5` dimensionality (384) is stated from memory and must be asserted at index time by embedding a probe string and reading the vector length, then writing the observed value into `meta.json`. Its max sequence length also needs checking against the 400-token chunk size; if chunks exceed it they are silently truncated at embed time, which degrades retrieval with no error.
- Token-count-based chunk sizing needs a tokenizer. If pulling one in proves heavier than it is worth, switch to a character budget of ~1600 and record `chunk_size_unit: "chars"` in `meta.json`. The field is stamped and guarded either way (6.5).
- The token-cost estimates in Section 8 are rough. Treat them as ordering information, not a budget.
- `registry.json` is written by `index` but read by no MVP command. Either give `status` a `--all-projects` mode that reads it, or drop it from Phase 1 and add it when something consumes it. Decide during Phase 1 rather than shipping a write-only file.
