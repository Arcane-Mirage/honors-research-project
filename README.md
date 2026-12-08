# CSR Lab

A research framework for measuring how structured, multi-stage processing and a document-relationship graph affect two tasks on customer-specific requirement (CSR) documents:

1. **Referenced-document extraction**: finding every document each requirement references.
2. **Potential conflict detection**: flagging requirements that may be incompatible, with
   source evidence, for human review.

> **Research question.** To what extent do structured, multi-stage processing and
> document relationship tracking improve the completeness and accuracy of referenced-document
> extraction and potential conflict identification in CSR documents, compared with a
> single-pass LLM approach?

---

## Quick start

Requires Python 3.11 or later.

**Windows (PowerShell)**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.lock
pip install -e . --no-deps
pytest
python scripts\run_demo.py
```

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.lock
pip install -e . --no-deps
pytest
python scripts/run_demo.py
```

## Commands

| Command | What it does |
|---|---|
| `csr-lab llms` / `llms models lmstudio` / `llms use lmstudio` | List LLM profiles, show what a server has loaded, change the default |
| `csr-lab build-graph [FOLDER] [--graph PATH] [--llm lmstudio]` | Analyse the PDFs in FOLDER (default: `input:` in the config, else the demo) and build up a saved graph |
| `csr-lab review DOCUMENT --graph PATH --llm NAME` | One document of a saved graph: a summary of every requirement, and potential conflicts (nothing is extracted again) |
| `csr-lab analyze FILES... --strategy graph_assisted --out result.json` | Analyse a document bundle (`.txt`, text `.pdf`, `.json`, or a folder) |
| `csr-lab experiment main --llm lmstudio` | Run a named experiment from `configs/experiments.yaml` with an LLM profile |
| `csr-lab evaluate result.json gold.json` | Score one result against one gold file |
| `csr-lab graph result.json --shared --conflicts --mermaid g.mmd --llm-text g.md` | Query, validate or export the relationship graph |
| `csr-lab analyze FILES... --graph PATH [--no-use-graph] [--no-update-graph]` | Also use and/or update a saved graph |
| `csr-lab graph-store info\|merge\|revisions\|prune\|remove-source\|export ... PATH` | Inspect, add to, prune and export a saved graph |
| `csr-lab strategies` | List strategies, including YAML-defined variants |
| `csr-lab workflow --strategy staged_verified` | Print a strategy's LangGraph workflow as Mermaid |
| `csr-lab generate-data [--pdf \| --incremental \| --noisy]` | Regenerate the dataset, or its PDF / saved-graph / PDF-artifact variant (same case and gold) |
| `csr-lab issuer-eval FOLDER --llm lmstudio` | Score issuer classification (llm / hybrid / rules) against the `issuer:` labels in the folder's documents.yaml |
| `csr-lab pdf-backends FILES_OR_FOLDER --out report.md` | Compare pypdf / pypdf_layout / pymupdf on real PDFs: artifacts, contents found, chapters, titles (no gold) |
| `csr-lab sweep NAME` | Run an experiment over a grid of settings (`sweeps:` in `configs/experiments.yaml`) |
| `csr-lab check-text SOURCE CHUNKS.json` | Check chunks/quotes against a source: verbatim, reworded (with the edits), missing text. No model |
| `csr-lab chunk FILES --out-dir DIR` | Run only the model chunking stage and write the chunks as JSON (input for `check-text`) |
| `csr-lab llm-check [--llm NAME \| --experiment NAME]` | Show the resolved endpoint, auth and served models; send one test request |
| `csr-lab schema --out schema.json` | JSON Schema of the exported result |
| `csr-lab history` | List experiments stored in SQLite |

`python -m csr_lab ...` works the same as `csr-lab ...`.

## Units of analysis: one chapter = one requirement

Every strategy cuts each document into whole chapters ([ingestion/chapters.py](src/csr_lab/ingestion/chapters.py))
and treats each chapter as **one requirement**. Its ID is document + chapter, e.g.
`REQ-CVS10-REV-2024-08-1.1.4`, so the same chapter gets the same ID in every run and in the saved graph.

- The chapter list comes from the **table of contents** when the document has one (dot-leader
  lines). Unnumbered entries (`Scope`, `Annex A ...`) are chapters too; headings missing from the
  contents and numbered lists stay inside their chapter; the contents pages are not analysed.
- Without a contents page, every numbered heading or numbered paragraph starts a chapter.
- The chapter text is verbatim (an exact slice of the extracted text) without the heading line.
- A contents entry worded differently in the body ('0 General provisions' / '0 General
  Regulations') is found by its number alone, or by its title under another number (a numbering
  typo in the contents); each such match is noted in the result's warnings.
- **Clauses** ([ingestion/clauses.py](src/csr_lab/ingestion/clauses.py), `clause_split`, on by
  default): contents pages often stop at `4.4.1`, so `4.4.1.1` ... `4.4.1.5` would stay in one
  unit. Each chapter with clause numbers in it is sent to the model, which returns only the heading
  lines (`"4.4.1.4 Analysis parts with export or transport restrictions"`); the chapter is cut at
  those lines locally, so every clause is its own verbatim requirement (`REQ-CVS10-REV-2024-08-4.4.1.4`)
  and the model never rewrites the text. List items and customer labels (`MAN:`) are not cut at.
  A failed call keeps the chapter whole. CVS10 + Formel Q Konkret: 9 calls, about 13k tokens.
- Knobs (`options.chunking.*`): `chapter_use_toc`, `chapter_toc_fallback`, `chapter_max_depth`
  (0 = every level; 2 keeps `4.4.1` inside `4.4`), `chapter_include_front_matter`, `clause_split`,
  `clause_split_numbered_only`, `clause_split_max_chars`.
- `csr-lab review` writes `review.md` as an outline, like folders (each parent chapter once above
  its clauses), `review.json` with every requirement's `title` and `section_path` (its parent
  chapters), and `conflicts.csv`. There is no requirements CSV.
- Informational chapters (scope, terms) are units too, so requirement precision against the
  synthetic gold is below 1 by design; `units.*` metrics score references independently of that.

**Documents without chapters** (fewer than `chunking.chapter_min_count` chapters: a contract,
a form, a letter) get no requirements. They are cut into verbatim passages of about
`chunking.passage_words` words, which are analysed for references and conflicts like chapters
(`document_passages` in the result, IDs `PSG-<document>-P001`). In the graph the passages are
stored on the document node, and what they state (references, exclusions, conflicts) is drawn
from the document node, with the passage IDs and quotes as evidence.

## System prompt: who the documents are read for

`system_prompt:` adds a few sentences to the reference, verification, conflict, summary and single-pass
prompts: which supplier the documents are read for, its customers and their other names, and companies
known not to be customers. It is off in [configs/default.yaml](configs/default.yaml); put your own company
in `configs/default.local.yaml` (see [Your own settings](#your-own-settings)).

- **Customers are issuers.** Each customer names its `issuer`; a customer's names also mean that issuer when
  documents are classified. An issuer need not be a customer.
- **The customer list is not complete.** An unlisted company is never treated as a non-customer. Text
  labelled for a customer ("Example Motors: ...") is tagged with it (`customer_scoping: tag`); a label
  naming an unlisted company is read as text for everyone. Only text labelled solely for companies in
  `non_customer_names` is skipped (`non_customers: skip|keep`) or, with `customer_scoping: filter`, hidden
  from the model; a label that also names a customer applies.
- The wording is in [prompts/system_prompt.py](src/csr_lab/prompts/system_prompt.py), with placeholders. Its
  fingerprint is stored in `metadata.prompt_versions.system_prompt`. `--no-system-prompt` compares without
  it; experiments use the reader their dataset names in its `manifest.json`.

## Your own settings

Two git-ignored files are laid over the shipped ones, so your settings never mix with the repository:

| File | Laid over | For |
|---|---|---|
| `configs/default.local.yaml` | `configs/default.yaml` | your company, customers, folders, any other setting |
| `configs/llms.local.yaml` | `configs/llms.yaml` | your own LLM connections (`profiles:`, `default:`) |

Keys go in `.env` (also git-ignored), never in a settings file. A profile with an unfilled placeholder or a
missing key is refused before any request is sent.

## Issuer groups: who published each document

After the references are found, one stage (`classify_issuers`) works out who issued every input
and referenced document, and the documents are grouped by issuer. References from a document of
one issuer to a document of another are the **cross-group references**.

- **Known issuers first.** `issuers.known` in [configs/default.yaml](configs/default.yaml) lists
  TRATON (shared CVS standards), International Motors, MAN, Scania, Volkswagen Group, VDA, AIAG,
  IATF, ISO/IEC, European Standards (EN/DIN), EU Legislation, US Legislation and International
  Treaties, each with a short description and examples. The model picks one of them, names a new issuer only when
  none fits (`allow_new`), or answers unknown. New names are offered to later batches and later
  bundles, so the same publisher is not named two ways.
- **Order of sources:** `issuer:` in documents.yaml, then the saved graph (documents classified in
  an earlier build are not asked again), then the issuers' identifier `patterns` (methods `hybrid`,
  the default, and `rules`), then the model. One batched call per 40 documents; every revision of a document
  shares one answer.
- **Output:** `issuer` / `issuer_source` on input and referenced documents and on graph nodes;
  `issuers` in the result (groups, cross-group links, how each document was classified); the
  `.llm.md` view lists documents under issuer headings with a "References between issuer groups"
  section; the `.overview.mmd` view draws one box per issuer; `build_report.md` has an issuer table
  per bundle and for the saved graph.
- **Knobs** (strategy options `issuer_classification.*`): `enabled`, `method` (`llm` / `hybrid` /
  `rules`), `allow_new`, `batch_size`, `header_chars`, `context_chars`, `reuse_saved`,
  `use_registry`. Sweep `issuer_method` compares the methods' calls and tokens on the synthetic
  case (its publishers are fictional, so it measures cost, not accuracy).
- **Accuracy against your labels:** `csr-lab issuer-eval FOLDER --llm NAME` runs only the issuer
  stage for each method with `use_registry: false` (the documents.yaml labels are hidden from the
  model and used as gold; identifiers and titles are still used) and writes `report.md` and
  `rows.csv` to `outputs/issuer_eval/`. Documents known only by identifier are shown with the
  sentence that cites them.

**Uses of the issuer groups** (each can be switched off):

- **Possible missed customer labels** (`coverage.references.customer_specific_unlabelled`, with each
  case in `customer_specific_mentions`; needs `customer_scoping` tag/filter): a reference in
  unlabelled text of a document that uses customer labels, to a document of a customer's (or a listed
  non-customer's) issuer other than the citing document's issuer ("Standard MAN 239" in a paragraph
  without "MAN:", which may be MAN-only text that would otherwise wrongly apply). A
  hint for review; also in `build_report.md` and the experiment metric `ops.possible_missed_labels`.
- **Saved-graph check by issuer** (`graph.saved_same_issuer`, off by default): new units are also
  paired with stored units of documents from the same issuer (a new CVS revision against every
  stored TRATON document), not only with documents linked by references. Topic overlap
  (`saved_min_score`) and `saved_max_pairs` still apply.
- **Precedence implied by issuer tier** (`conflicts.issuer_tier_precedence`): each issuer has a
  `tier`, ordered by `issuers.tier_order` (law > customer > industry standard; ISO/IEC and EN/DIN
  count as industry standards, and the order matches CVS10's stated order CVS10 > Formel Q > IATF
  16949 / ISO 9001). A conflict between documents of different tiers gets
  `issuer_tier_status: implied_by_issuer_tier` and `issuer_tier_prevailing_document_id`. This is an
  implication, never stated in the documents, and is kept apart from `precedence_status`
  (precedence the documents state), so the two can always be told apart.

```yaml
# documents.yaml: an issuer you state yourself always wins
documents:
  - file: ISQ-011-PR Restricted Substance Reporting Procedure Rev C.pdf
    issuer: International Motors
  - identifier: MPAPS-B-50        # a document you do not have
    issuer: International Motors
```

`issuer:` also works in `documents.yaml` entries that give a file without a printed identifier its
real one (`identifier: 2000/53/EC`), so citations ("Directive 2000/53/EC") reach the loaded file.

## Running it on your documents

1. Put the PDFs in a folder. It can be nested to any depth: every folder with documents is a category,
   and a nested folder is a sub-category of its parent. Links between documents do not depend on it.
2. Start your model server (for LM Studio: load a model and start its server), then run:

   ```bash
   csr-lab build-graph ~/Documents/CSRs --llm lmstudio                  # every subfolder -> graphs/main.json
   csr-lab analyze ~/Documents/CSRs/traton --llm lmstudio --out result.json   # one folder (or files), one result
   ```

   To use the same folder every time, set `input:` in `configs/default.local.yaml`
   and run `csr-lab build-graph` without a folder. With no folder at all, both commands run on the
   synthetic demo documents (`build-graph` then writes `graphs/demo.json`, never your real graph).
3. Read the output in `result.json`.

**Optional: `documents.yaml`.** If a document has no identifier in its text (it is known only by
name), put a `documents.yaml` in its folder:

```yaml
documents:
  - file: Base Agreement.pdf          # a file in this folder
    identifier: BASE-AGREEMENT
    title: Base Agreement
    aliases: [The Agreement]
  - identifier: OTHER-STANDARD        # a document you do not have: names only
    title: Other Standard
```

**Settings.** Who the documents are read for: see [Your own settings](#your-own-settings).

## Experimental conditions

Each condition adds one thing to the previous one, so adjacent pairs isolate one effect.

| Condition | Name | Adds | Comparison isolates |
|---|---|---|---|
| A | `single_pass` | One structured call per group of chapters returns references and conflicts | baseline |
| B | `staged` | Separate reference and pairwise-conflict stages | A→B: task decomposition |
| C | `staged_verified` | Evidence validation, distractor/duplicate checks, coverage audit, bounded targeted re-extraction, conflict-evidence check | B→C: explicit verification |
| D | `graph_assisted` | Graph-informed alias resolution, known-document audit, candidate selection, context retrieval, exclusion/precedence rules | C→D: graph-informed processing |

Important for interpretation:

- All conditions get the same chunks, the same model settings and the same scoring. Every
  condition exports a relationship graph, but only D uses it to make decisions. Graph use is
  logged (`metadata.graph_decisions`, `graph_informed` on each LLM call).
- Later conditions make more model calls. Cost is reported next to accuracy; an
  improvement may come from extra computation rather than structure.
- An improvement in D comes from specific graph *uses* (each can be switched off), not from
  LangGraph, which only orchestrates the steps. Ready-made ablations are in
  `configs/experiments.yaml` (`ablation_mock`, `candidate_selection_mock`).

A second family starts from **model-made chunks** instead of chapters (the industry approach):
fill a batch to N words, ask the model for semantic chunks, treat each chunk as one requirement:

| Name | Chunk text |
|---|---|
| `llm_chunked` | as returned |
| `llm_chunked_repaired` | replaced by the aligned source text when reworded |
| `llm_chunked_merge_llm` (variant) | as returned, plus model-only reference merging |

See
[docs/experiment_design.md](docs/experiment_design.md) for metrics, matching rules and
statistics guidance, and [docs/integration.md](docs/integration.md) for reusing the pieces in
another evaluator.

## Transfer experiments: is each improvement worth it?

Each experiment changes one step and keeps everything else fixed. Run any of them offline
with the mock model, or with a real model by overriding `llm:`.

| Experiment / sweep | Question | Read in `report.md` |
|---|---|---|
| `practice_vs_pipeline_mock` | Industry-style pipeline vs staged + verified + guarded merging, end to end | all tables; cost per page / gold requirement |
| `chunking_mock`, sweep `chunk_size` | Model chunks (as returned / repaired) vs whole chapters | per-requirement vs unit-level F1, verbatim rate, error causes |
| `merging_mock`, sweep `merge_errors` | Model-only vs guarded (hybrid) reference merging | reference errors by cause, merges applied/rejected |
| `pdf_mock`, sweeps `pdf_preprocessing`, `text_vs_pdf` | PDF reader and header/footer removal | requirement verbatim/location accuracy, spurious references |
| sweep `registry` | What `documents.yaml` adds on name-only documents | refs to loaded docs, unresolved-alias errors, chapter-link F1 |
| `customer_scoping_mock`, sweep `customer_scoping` | Hiding non-customers' paragraphs from the model (synthetic: Brennic, Ostra) | other-customer errors, precision, extract_references tokens |
| sweep `pdf_noise`, `noisy_mock` | PDF artifacts, with and without artifact-insensitive quote matching | artifact-matched quotes, conflict evidence validity |
| sweep `structure` | Delta-document links and precedence labels | chapter-link F1, precedence accuracy |
| sweep `issuer_method` | Issuer patterns vs the model (llm / hybrid / rules) | classify_issuers calls and tokens, unclassified, new issuers |

```bash
csr-lab experiment practice_vs_pipeline_mock
csr-lab sweep merge_errors
csr-lab chunk data/synthetic/text/documents/heldout_halvard_delta/hvg_cvs_20.txt --out-dir chunks/
csr-lab check-text data/synthetic/text/documents/heldout_halvard_delta/hvg_cvs_20.txt chunks/hvg_cvs_20.chunks.json
```

**Knobs** (strategy options, set in a variant under `strategies:` or swept with `options.*`):
`chunking.method` (`chapter`/`llm`), `chunking.chapter_use_toc`, `chunking.chapter_max_depth`,
`chunking.repair` (`none`/`source_slice`), `chunking.batch_words`, `chunking.target_chunk_words`,
`reference_merging.method` (`deterministic`/`llm`/`hybrid`), `reference_merging.protect_revisions`,
`reference_merging.protect_identifiers`. Processing settings (shared by all strategies):
`processing.pdf_backend` (`pypdf`/`pypdf_layout`/`pymupdf`), `processing.pdf_strip_repeated_lines`.
Mock error rates for the new model tasks: `llm.mock.merge_revision_drop_rate`, `merge_confusion_rate`, `merge_alias_miss_rate`.

## Choosing the LLM

Any OpenAI-compatible chat-completions server works. Connections are named **profiles** in
[configs/llms.yaml](configs/llms.yaml): `mock` (offline), `lmstudio`, `llama_cpp`, `openai`,
`azure`. Every command that calls a model takes `--llm NAME`:

```bash
csr-lab llms                          # list profiles; * marks the default
csr-lab llms models lmstudio          # what LM Studio has downloaded / loaded (+ quantisation)
csr-lab llm-check --llm lmstudio      # one test request
csr-lab experiment main --llm lmstudio
csr-lab build-graph --llm lmstudio
csr-lab llms use lmstudio             # make it the default (or CSR_LAB_LLM=lmstudio in .env)
```

**LM Studio**: Developer tab > Start Server (or `lms server start`), load one model. The
`lmstudio` profile has `model: auto`, so whichever model is loaded is used and its real name is
stored with every result; switching models needs no config change. If several models are
loaded, `auto` stops and lists them: unload one, or pass `--model KEY`. LM Studio's default
context length is often too small for these prompts; load models with 16k+ context.

Which profile applies:

1. `--llm NAME` on the command line (for experiments it replaces the experiment's `llm:`);
2. otherwise the experiment's own `llm:` (a profile name like `llm: lmstudio`, or settings);
3. otherwise `$CSR_LAB_LLM`, else `default:` in `configs/llms.yaml`.

`--model` and `--base-url` adjust the chosen profile for one run. The experiment `main` has no
`llm:` of its own, so it runs with whatever profile you select.

**llama.cpp**: `llama-server -m /path/to/model.gguf -c 16384 -ngl 99 --port 8080`, then
`--llm llama_cpp`. **Commercial API**: key in `.env` as `OPENAI_API_KEY`, set `model:` in the
`openai` profile. **Azure OpenAI**: add a profile to `configs/llms.local.yaml`. Keyless (Microsoft Entra ID):
`auth: {method: azure_identity}` after `pip install azure-identity`; API key:
`auth: {method: env, header: api-key, scheme: null}`. `auth: {method: command, command: ...}`
uses any command that prints a token.

Structured output uses the server's JSON-schema mode when available. If the server rejects
it, the client switches to schema-in-prompt mode and records a warning; replies are always
validated against the Pydantic model, retried a bounded number of times, and recorded as
failures if still invalid. Token counts and cost are stored only when the server reports them.

## Adding a strategy

Without code, as a variant in `configs/experiments.yaml`:

```yaml
strategies:
  graph_assisted_no_context:
    base: graph_assisted
    description: Condition D without graph context in conflict prompts
    options: {graph: {context_retrieval: false}}
```

In Python, register a `StrategySpec` (optionally with a custom `builder` returning a compiled
LangGraph workflow) with `csr_lab.pipelines.registry.register_strategy`. The runner and
evaluator need no changes because every strategy returns an `AnalysisResult`.

## Output

Each analysis produces one JSON document (schema version `0.7.0`), validated by Pydantic:

- `document_passages`: passages of documents without chapters, with their references (not requirements);
- `requirements`: one per chapter: chapter, verbatim text, source offsets and pages, `referenced_document_ids`, per-mention
  evidence, and `department: null` (assignment is deliberately deferred);
- `referenced_documents`: canonical identifier, raw spellings, revision, type, issuer, `content_available`;
- `issuers`: documents grouped by issuer, references between issuer groups, how each document was classified;
- `relationships`: graph edges (`contains`, `references`, `explicitly_excludes`,
  `explicitly_takes_precedence_over`, `potentially_conflicts_with`, ...) with evidence;
- `potential_conflicts`: two units (requirements, passages, or units already in the saved graph:
  `related_saved_ids`), type, evidence from both sides,
  `review_status: requires_human_review` (the only allowed value);
- `coverage`: what was not examined, e.g. referenced documents whose content was not provided;
- `metadata`: strategy, options, model, prompt versions, seeds, initial vs verified references,
  graph decisions, every LLM call, cost.

Field-level documentation: [docs/output_schema.md](docs/output_schema.md). JSON Schema:
[docs/analysis_result.schema.json](docs/analysis_result.schema.json). Example (mock) output:
[data/examples/](data/examples/).

## Dataset

`data/synthetic/` is a small fictional demo, so you can try the pipeline and the experiments
without real documents: a customer standard built on a base agreement, plus an answer key
(`ground_truth/`) that experiments score against. It also comes as PDFs (`pdf/`), with PDF text
errors (`noisy/`), and split for the saved-graph experiment (`incremental/`).
`csr-lab generate-data` rebuilds it; don't edit the files by hand.

Running a command without a folder uses this demo. To analyse your own documents, see
[Running it on your documents](#running-it-on-your-documents); real documents have no answer key,
so they are analysed, not scored. To score your own documents, add them as a dataset with a gold
file ([data/README.md](data/README.md)).

## Results and storage

`csr-lab experiment NAME` writes to `outputs/<experiment-id>/`:

- `report.md`: concise tables (references, conflicts, requirements, graph, cost, paired
  per-case comparison against the baseline, failures);
- `summary.json`, `per_case_metrics.csv`, `per_run_metrics.csv`, `llm_calls.csv`;
- `predictions/<strategy>/rep<k>/<case>.json`: every result.

The same records go to SQLite (`outputs/experiments.sqlite`; tables `experiments`, `runs`,
`case_results`, `metrics`, `llm_calls`) together with the configuration, dataset hash, prompt
hashes, git commit and package versions. `outputs/` is git-ignored.

## Saved (persistent) graph

Every run builds a graph for its own documents. A **graph store** (one JSON file,
[src/csr_lab/relationships/store.py](src/csr_lab/relationships/store.py)) merges those graphs
so knowledge builds up across runs. It is kept apart from the SQLite file: SQLite records
experiment runs, while the store is reusable knowledge that a CSR evaluator can curate.

**Building a graph from your own PDFs.** Give `build-graph` a folder. Every folder with documents, at any
depth, is one bundle; a nested folder is a sub-category of its parent and inherits its `documents.yaml`.
`--strategy relationships` builds the links only (no conflict checks), which is the cheap way to map a
whole library; `csr-lab review` then uses that graph. Chapter links and name matches are completed across
folders, laws stay leaf nodes (`graph_store.reference_only`), `--max-tokens` limits a run,
`--retry-incomplete` redoes files with failed calls, and `--dry-run` lists everything first:

```bash
csr-lab build-graph ~/csr_docs --dry-run              # what would run, what is already in the graph
csr-lab build-graph ~/csr_docs --llm lmstudio         # -> graphs/main.json
csr-lab build-graph ~/csr_docs --graph graphs/traton.json --llm lmstudio
csr-lab build-graph --graph graphs/main.json --no-update-graph   # use it, do not change it
```

| Setting | Flag | Config (`graph_store:` in default.yaml) |
|---|---|---|
| Which graph | `--graph PATH` | `path: graphs/main.json` |
| Graph-assisted strategies start from it | `--use-graph` / `--no-use-graph` | `use: true` |
| Merge the results into it | `--update-graph` / `--no-update-graph` | `update: true` |
| Write the views below | `--no-views` | `write_views: true` |

Files already merged (same bytes) are skipped, so re-running after adding files only analyses
the new ones (`--force` redoes them). The graph is saved after each bundle. Each build writes
`outputs/graph_builds/<time>-<graph>/build_report.md` (graph size before/after, and per bundle:
requirements, references, conflicts, nodes/edges added, model calls, tokens, seconds).

**What goes in.** PDFs, Word documents and Excel workbooks form the data pool
(`input_formats: [.pdf, .docx, .xlsx, .xlsm]`; old binary `.doc`/`.xls` files are not read: save
them as `.docx`/`.xlsx`); other files are listed as skipped in the build report. Word text is
rendered with its automatic heading numbers written out, so chapters are found as in a PDF
(`ingestion/docx.py`); a table row with a clause number in its first cell ('0.1 | Topic | Text')
starts a chapter too, and in a document with page or section breaks (a scan converted to Word)
lines repeated at the top or bottom of the pages ('Page 3/15', a 'Copy' stamp) are removed like
PDF headers (`processing.pdf_strip_repeated_lines`). In an Excel workbook (`ingestion/xlsx.py`)
every table sheet is cut into rows, each value written with its column name ('Requirement: The
supplier shall ...'); a clause number in a cell ('4.4 Source Inspection', '1.5.9. ...') starts a
unit even in a row without the table's '#', a clause heading further inside a cell starts another,
and units are named after their clause numbers. Data tables (code or name lists) go in runs of
whole rows, and text sheets are cut at the clause headings in their cells (both up to
`chunking.sheet_max_chars`). A workbook of blank forms only is one passage, and the model is asked
once what the form is for (`processing.spreadsheets.form_purpose`, shown on its graph node).
`documents.yaml` can correct a sheet's guessed layout (`sheet_layout: {Matrix: table}`). Any document an analysed document
references becomes a node, also when it is not in the pool or nobody has it ("referenced only,
content not provided").

**Adding to a finished graph.** The graph is meant to be built once and then amended. When a
new bundle is analysed with `--use-graph` (the default), graph-assisted strategies also check
its chapters and passages for conflicts against the requirements and passages already in the
graph (`check_saved_conflicts`). Only pairs whose documents are linked by references are
checked (the new text references the stored document, the stored text references the new
document, or both reference the same not-too-common document), with some topic overlap
(`graph.saved_min_score`), at most `graph.saved_max_pairs` pairs. These conflicts carry
`related_saved_ids` and become graph edges with `found_by: saved_graph_check`. After each
update, conflicts that involve requirements of a superseded revision are dropped
(`graph_store.prune_superseded_conflicts`); re-analysing a document replaces its requirements,
passages and their edges. `--no-use-graph` analyses a bundle on its own.

**Graph formats.** JSON is the graph itself. Next to `graphs/main.json`, every update writes:

- `main.overview.mmd`: Mermaid, one box per document;
- `main.detail.mmd`: Mermaid with every requirement;
- `main.llm.md`: Markdown for an LLM: documents by name and revision, each requirement's
  verbatim text with what it refers to, and potential conflicts.
  The same view: `csr-lab graph result.json --llm-text g.md`, `graph-store export PATH --llm-text g.md`.
  
**Curating.**

```bash
csr-lab analyze docs/rev_d/ --graph graphs/main.json              # use + merge one bundle
csr-lab graph-store info graphs/main.json                          # size, validation
csr-lab graph-store sources graphs/main.json                       # every analysis, with files and model
csr-lab graph-store revisions graphs/main.json DOC-CVS10           # what changed
csr-lab graph-store remove-source graphs/main.json ANL-...         # undo one analysis
csr-lab graph-store prune graphs/main.json --superseded --mock     # clean up
```

- **Provenance:** every node and edge lists the analyses that produced it; `remove-source`
  undoes one.
- **Revisions:** revisions of a document are ordered by `set-revision-order`, else by ISO
  effective dates. Consecutive revisions are compared chapter by chapter (unchanged, changed,
  moved, removed, added). Older requirements become `superseded`, not deleted.
- **Re-analysis:** analysing a document revision again replaces its stored requirements
  (`merge --accumulate` keeps both readings).
- **`--use-graph`:** graph-assisted strategies may use the store's *documents*
  (identifiers, names, revisions) for alias resolution and the known-document audit. The
  exported result still contains only the run's own documents; `metadata.saved_graph` records
  which store (fingerprint) was used. Other strategies ignore it with a warning.
- Experiments read a saved graph only when they name one (`saved_graph:`) and never write to it.

**Does the saved graph help?** `csr-lab experiment saved_graph --llm lmstudio` (offline:
`--llm mock --repetitions 3`) measures it the way the graph is used for real documents. Each multi-document synthetic case is
split (`data/synthetic/incremental/`): its supporting documents are built into a graph with
`build-graph` (`graph_input/`, using the experiment's model), then the CSR alone is analysed by
`graph_assisted` with that graph and by `graph_assisted_no_saved` without it, and both are graded
against the same gold. Only the CSR's own requirements and references are scored; conflicts count
when one side is in the CSR, and a conflict found against the graph is matched to gold by the
stored text. The report shows the graph (size, build cost) and, per strategy, the conflicts found
against it ("With saved graph (correct)"). To grade against your own graph instead, use
`saved_graph: {path: graphs/main.json}`. Sweeps work on it too (`csr-lab sweep saved_graph_pairs`):
the graph is built once and shared by every setting, unless the grid changes how it is built
(`llm.*`, `processing.*`, `system_prompt.*`) or sweeps `saved_graph` itself.

## Architecture

```
src/csr_lab/
  schemas.py        export schema (integration contract) + gold schema
  config.py         typed YAML/env configuration
  ingestion/        loader (txt/pdf/json), chapters, labelled-line segmentation, model chunking
  llm/              provider interface + validated structured output, OpenAI-compatible client, auth, mock model
  prompts/          versioned prompt text + response models
  extraction/       grounding, fidelity check, normalisation, requirements, references, verification, merging, graph audit
  relationships/    JSON graph builder, queries and flagging rules, structural validation
  conflicts/        candidate selection, pairwise detector, evidence validation
  pipelines/        strategies, registry, LangGraph workflows, nodes, final assembly
  evaluation/       matching, metrics, gold re-anchoring, runner, sweeps, reports
  storage/          SQLite experiment store
  datasets/         synthetic generator, PDF and chunked variants, manifest loader
```
