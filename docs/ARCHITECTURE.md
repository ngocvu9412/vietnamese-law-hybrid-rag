# Architecture and trust boundaries

## Storage

PostgreSQL with pgvector is the canonical online store. `legal_documents` preserves source identities, paths, hashes and metadata. `legal_chunks` stores complete Article parents and retrievable children. `corpus_releases` and release memberships preserve release-specific content and vector/model identity. Publication runs in a transaction; a request uses one pinned release. Vectors are 384-dimensional and exact cosine search runs inside PostgreSQL. The optional file index is an ingestion artifact and offline test adapter, not the application's search database.

BM25 is computed by the Python retriever over release-pinned text loaded from PostgreSQL. It is not mislabeled PostgreSQL full-text ranking. Accent-preserving and folded lexical signals feed reciprocal-rank fusion with pgvector results. Legal identifier filters are applied before final selection. Article parents are deduplicated, retained intact, and cited with child locations.

## Ingestion

Original PDFs are never modified. Per-page artifacts preserve text, native/OCR method and layout blocks. Structure parsing uses conservative legal heading patterns and flags ambiguous numbering. OCR is local PyMuPDF/Tesseract with Vietnamese and English language data. Tables can be flattened by OCR and are explicitly unreviewed; extracted text must not be mistaken for a faithful table reconstruction.

Metadata enrichment creates source-located title/number candidates for search, not verified legal metadata. Original chunk text is separate from contextual embedding text. Filename descriptions alone do not improve vector search unless included in the indexed context; neither filenames nor OCR results establish legal validity.

## Answering

Default answers are Vietnamese-labelled source quotations, not model-written legal opinions. The optional remote adapter is disabled by default and is gated on configuration, explicit request and evidence validation. Structured output, evidence ID validation and exact quotation checks prevent invented citations but do not prove semantic entailment. Unknown applicability and missing dependencies must not produce definitive current-law conclusions.

## Runtime

FastAPI and a static UI bind to loopback. Optional bearer authentication protects corpus routes. This is a single-operator prototype, not a tenant-isolated public service. Source PDF endpoints resolve known database document IDs rather than arbitrary user paths. UI rendering uses textContent. Request sizes, concurrency and rate are bounded. Logs omit raw questions, answers and credentials. Small in-memory exact caching is version/date/scope/model keyed; no Redis is introduced.

## Deliberate limits

No automatic official-source verification, expert-reviewed applicability dataset, comprehensive amendment consolidation, full legal-history engine, calibrated entailment model, or production deployment is claimed. No autonomous legal filings or actions exist. Missing legal evidence cannot be repaired with fabricated content. Advanced reranking and optional remote calls require their own measured evaluation.
