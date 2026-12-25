# Vietnamese Law Hybrid RAG

Vietnamese legal document OCR, structure-aware hybrid retrieval, PostgreSQL/pgvector search, and source-cited research.

## Implemented capabilities

- Local Vietnamese/English OCR with resumable ingestion and source-page provenance.
- Structure-aware Article/Clause chunks with full-parent context expansion.
- Multilingual dense retrieval combined with BM25 using reciprocal-rank fusion.
- PostgreSQL + pgvector storage, exact vector search, and immutable corpus releases.
- Source-cited quotation answers, applicability safeguards, and explicit abstention.
- Local FastAPI service and Vietnamese browser interface.
- Retrieval evaluation, provenance audits, and regression tests.

Validated locally on 55 PDFs / 1,703 pages, with 6,906 child vectors; two documents remain quarantined for OCR review. The final verified test run passed 199 tests. This is a working research prototype, not a legally validated production service.

A local learning prototype for source-traceable Vietnamese legal research. PostgreSQL + pgvector is the application data store. Original PDFs remain in the shared `../data` directory. This is not a verified legal-advice product.

## Run on this machine

Open a terminal in the project directory.

```powershell
# Docker Desktop must be running.
docker compose up -d --wait
.venv\Scripts\python.exe -m vn_law.cli status
.venv\Scripts\python.exe -m vn_law.cli serve
```

Open http://127.0.0.1:8000. The server deliberately binds to loopback only. `serve` keeps the terminal occupied; Ctrl+C stops it. The database listens only at 127.0.0.1:55432 and persists in the Compose named volume. Do not run `docker compose down -v` unless you intend to delete its data.

The existing `.env` contains generated local credentials. Do not commit it or replace it with `.env.example` while the existing database volume is in use. Changing the environment password does not change an initialized database's password.

If `docker` is not on your terminal's PATH, reopen the terminal after installing Docker Desktop.

## Build / rebuild the corpus

```powershell
.venv\Scripts\python.exe -m vn_law.cli db-init
.venv\Scripts\python.exe -m vn_law.cli ingest --data data --ocr
.venv\Scripts\python.exe -m vn_law.cli enrich
.venv\Scripts\python.exe -m vn_law.cli index
.venv\Scripts\python.exe -m vn_law.cli publish
```

OCR can take substantial time on the 1,703-page source collection. Cached document extraction makes reruns resumable. PDFs are never rewritten. OCR data files for Vietnamese and English are in `output/tessdata`. OCR output is an unverified transcription, not an official source. Inspect the PDF before trusting a quotation, especially tables, amendment numbering, dates, or amounts.

Indexing uses local multilingual embeddings; initial model download needs network access, but legal text is not sent to an embedding API. Dense-index failures are reported rather than replaced by fake vectors. `index --lexical-only` explicitly builds a lexical baseline. Publication imports text, metadata, parent links and vectors into PostgreSQL atomically. JSON and NumPy files are staging/diagnostic artifacts, not the online database.

## CLI queries

```powershell
.venv\Scripts\python.exe -m vn_law.cli ask "Điều 5 quy định những gì?" --article 5
.venv\Scripts\python.exe -m vn_law.cli ask "Quy định có hiệu lực không?" --date 2026-12-25 --verified
.venv\Scripts\python.exe -m vn_law.cli smoke-dataset
.venv\Scripts\python.exe -m vn_law.cli evaluate evals/candidate_smoke.jsonl
.venv\Scripts\python.exe -m pytest -q -rs
```

Specify `--document <internal document ID>` when an Article number could occur in multiple laws. The UI provides a document selector.

Research mode returns source excerpts and provenance with explicit uncertainty. Verified mode requires reviewed sources, evidence of validity, and coverage for the requested date. Since automated ingestion does not confer legal validity, abstention is expected until review records exist. Missing amendments and dependencies cannot be filled using model guesses.

## Part 1: learning foundations

This project applies lessons from [rohitg00/ai-engineering-from-scratch](https://github.com/rohitg00/ai-engineering-from-scratch). See [the lesson-to-feature mapping](docs/LEARNING_PATH.md) for the lessons studied, implemented capabilities and techniques deliberately deferred.

## Component mapping

- Unit 1: `ingestion.py`, `retrieval.py`, `storage.py`, `migrations/001_initial.sql` — structure-aware children/full Article parents, original vs embedding text, exact identifiers, BM25, embeddings, RRF and pgvector search.
- Unit 2: `answering.py`, `service.py` — evidence-only prompts, structured answers, citation/quotation validation, context budgets, bounded optional generation.
- Unit 3: `evaluation.py`, `api.py`, `static/`, tests — integrated pipeline, retrieval metrics, abstention, cache isolation, HTTP/UI and regression checks.

## Source and validity safeguards

- Original content and contextual embedding prefixes are separate.
- Hash/location-derived identifiers are independent of PDF filenames.
- Citations are assembled from actual source records, not invented by a model.
- Raw files and extracted page/location artifacts support manual source checking.
- Unverified OCR, suspicious numbering, layouts and missing dependencies stay visible in the review queue.
- Effective dates are not inferred from promulgation dates, filenames or download timestamps.
- Historical versions are not automatically consolidated into a claimed current law.
- The API is for one trusted local operator; this is not a public multi-user deployment.

## Optional remote generation

Default operation is local quotation-based research, not LLM synthesis. To enable the optional adapter, configure approved endpoint/key/model variables listed in `.env.example`, explicitly opt in with `VN_LAW_ALLOW_REMOTE=1`, and pass `ask --generate`. Unverified or incomplete evidence remains blocked from definitive generated legal answers. Provider calls have bounded retries and timeouts; missing usage/prices are unknown, not fabricated zero costs. No paid provider calls were authorized by setup alone.

Schema validation and quotation membership are not proof of semantic entailment. Independent expert review remains necessary; the software does not claim to prove legal correctness.

## Folder layout

`src/`, `tests/`, `migrations/`, configuration and application documentation belong to this Unit folder. `data`, `output`, and `.venv` are Windows junctions to shared resources in the parent directory. Redundant root configuration and compatibility source links have been removed; the editable Python installation now points directly to this Unit folder. Do not recursively delete linked resources without understanding junction behavior.

`Instructions.md` is the current specification. `PLAN.md` is an older learning plan and does not describe the current implementation status. See `docs/EVALUATION.md` and `REPORT.md` for tested properties, limitations and actual results.
