# Verification report

## Implemented and exercised

- PostgreSQL + pgvector container running on loopback port 55432, persistent named volume.
- Document/Article/Clause ingestion with local Vietnamese OCR and resumable per-document checkpoints.
- Immutable original PDFs, source hashes, page artifacts, original versus embedding text, conservative review queue.
- Relational publication, release-pinned metadata and exact pgvector cosine search.
- BM25 + dense RRF retrieval, identifier filters, complete parent expansion and conservative validity checks.
- Default Vietnamese quotation-based answers, deterministic citations and abstention on unsupported validity.
- Optional remote adapter with bounded validation/retries; no real remote generation was run.
- Local HTTP/UI, input limits, optional bearer token, bounded concurrency, scoped exact cache and privacy-conscious logs.
- Retrieval evaluation harness with explicit candidate versus expert-reviewed labels.

## Real execution results

Latest full test command:
`VN_LAW_RUN_REAL_DENSE=1 .venv/Scripts/python.exe -m pytest -q -rs`

Result: **198 passed in 13.71s**, exit code 0. This includes local embedding-model execution and database integration checks, not expert validation of law.

An interim actual-PDF snapshot was indexed and published for integration testing:
- 24 documents.
- 1,334 child vectors and 1,570 total parent/child records.
- 384-dimensional `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` embeddings.
- This supported multilingual model was selected because the preferred multilingual E5 model was not supported by the installed FastEmbed registry. It is a baseline, not an assertion of best Vietnamese legal quality.

HTTP checks against the running local server:
- Home, health/live, health/ready, JavaScript and CSS: HTTP 200.
- Actual Article lookup: HTTP 200, hybrid backend, one matching parent and source quotation.
- Verified-mode query against unreviewed sources: HTTP 200, zero applicable evidence.

The 12-case automatically generated exact-ID smoke dataset had recall@1 and MRR@1 of 1.0. These are deliberately easy mechanical identity checks, not a natural-language retrieval benchmark or legal gold set. Legal correctness, faithfulness and OCR accuracy remain unmeasured. Release approval is false.

## Full-corpus run

Full OCR processing completed for all 55 PDFs / 1,703 pages. The full release was published to PostgreSQL with 1,206 Article/section parents and 6,906 embedded child chunks. Two source documents remain quarantined and contribute no searchable chunks. All original hashes and extracted-text source spans passed the provenance audit.

The finalization script exited successfully after indexing, publication, evaluation and tests. `output/completion-report.json` records the actual counts and hybrid-query check. Live HTTP verification confirmed readiness with 55 sources, hybrid Article retrieval, and successful download of a renamed PDF.

Final test suite: **199 passed**, including real embedding-model and PostgreSQL tests. No legal accuracy claim follows from these tests.

Artifacts:
- `output/completion-report.json`
- `output/provenance-audit.json`
- `output/evaluation.json`
- `output/rename-plan.json`
- `output/ingestion-run.log`
- `output/finish-pipeline.log`

## Known limitations / remaining review

- OCR has visible Vietnamese spacing/character errors; table layout and amended-Article numbering require human source comparison.
- All 55 PDFs have been renamed to `2026_QH16_<number>_<descriptive-title>.pdf`; raw-byte hashes were rechecked unchanged. Titles/numbers remain source-transcribed candidates, not official verification. The reversible mapping is `output/rename-plan.json`.
- Two documents remain quarantined because OCR found an image page without extractable text. Their originals and extracted pages are retained, but they are not searchable evidence.
- No reviewed effective-date coverage or comprehensive amendment/dependency history exists; verified mode correctly abstains.
- The full legal golden dataset requires qualified review. Mechanical tests cannot provide it.
- Remote synthesis, calibrated judges, multilingual reranker performance, production security, backups/restore and public deployment are not validated.
- No live external model call, paid legal-data collection or public deployment was performed.

See README.md for operation and docs/ARCHITECTURE.md for boundaries.
