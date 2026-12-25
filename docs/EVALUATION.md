# Retrieval evaluation and legal-review boundary

## APIs

```python
from pathlib import Path
from vn_law.evaluation import evaluate, make_smoke_dataset

# Uses actual supplied corpus parents; never writes invented legal examples.
make_smoke_dataset(Path('output/corpus.json'), Path('output/smoke.jsonl'), limit=12)
# Default store is PostgresStore, configured through VN_LAW_DATABASE_URL.
report = evaluate(Path('output/smoke.jsonl'), Path('output/evaluation.json'))
```

`evaluate(dataset_path: Path, output_path: Path, store=None) -> dict` always
constructs `PostgresRetriever`. A supplied store must implement its storage
contract. Database failures propagate; they are not converted into successful
abstentions or silently replaced with local retrieval. The adapter pins the
loaded corpus release. The report records that release and dataset SHA-256.
CLI command registration is maintained separately.

## JSONL contract

Each nonblank line is an object with required fields:

| Field | Meaning |
|---|---|
| `id` | Unique nonempty case identifier |
| `query` | Nonempty question |
| `as_of_date` | Explicit ISO date, avoiding moving evaluation dates |
| `document_id` | Exact document ID, or null for unrestricted questions |
| `article_number` | Article identifier string, or null |
| `mode` | `research` or `verified` |
| `category` | Human-assigned intent: e.g. factoid, semantic, multi-hop, whole-section, temporal, amendment, exception, unanswerable |
| `gold_parent_ids` | Unique parent IDs from the pinned corpus |
| `review_status` | `expert_reviewed`, `candidate`, or `synthetic` |
| `expected_abstention` | Optional boolean; required true when gold is empty |

An optional `release_id` must match the corpus. Gold IDs must exist and match
any document/article restrictions. Invalid cases abort before searches.
Multiple gold parents and unrestricted cross-document questions are supported.
Empty gold describes abstention cases, not automatically perfect retrieval.

Review labels are supplied assertions, not authenticated attestations. Real
expert review needs reviewer identity, date, rationale, source verification,
applicability evidence, completeness checks, and adjudication outside this
mechanical runner. Never relabel generated smoke candidates as reviewed just
to make a dashboard green.

## Metrics

The runner requests ten primary parent hits and computes binary-relevance
recall, precision, reciprocal rank (MRR when macro-averaged), and nDCG at
`k = 1, 3, 5, 10`. Parent IDs are deduplicated in first-hit order. Related
context is retained inside raw hits but is not counted as primary retrieval.

- Recall@k: relevant unique parents retrieved / all gold parents.
- Precision@k: relevant unique parents retrieved / k, even with fewer hits.
- RR@k: reciprocal rank of the first relevant hit, zero if none.
- nDCG@k: binary gain with log2(rank + 1) discounts, divided by the ideal DCG
  for min(k, number of gold parents).
- Empty gold: all four ranking metrics null, excluded from macro averages;
  abstention expectations are scored separately.
- Retrieval abstention: no primary hits. Accuracy is measured only where an
  explicit expected abstention was provided. This is **not** an answer safety
  assessment; an unverified research hit is not a legal conclusion.

Each aggregate metric includes mean, contributing case count, and a 95%
case-level percentile-bootstrap interval: 2,000 resamples, seed 1729,
nearest-rank endpoints. Singleton intervals collapse to their observed value;
empty aggregates return null. Intervals are deterministic for unchanged ordered
inputs/results. They quantify sampled-case variability, not legal certainty,
and do not correct selection bias or correlation between cases.

Groups are reported overall, by supplied `category` (`per_intent`), and by
review status. Candidate/synthetic metrics are not pooled into an asserted
expert legal-performance score. The retriever's predicted intent is recorded
separately; supplied categories are used because an explicit date can cause the
current retriever to label an otherwise factoid question as temporal.

Per-case records contain the full primary hits (including related context),
measured wall-clock search latency and adapter latency, backend, warnings,
abstention, citation membership checks, and ranking metrics. Timing excludes
initial retriever construction and is observational, not deterministic.

Citation membership checks each primary hit against the pinned parent,
document and child records and the canonical citation renderer. A matching
citation demonstrates provenance consistency only. No hits give null citation
membership rate rather than vacuous success. Related-context citation quality
is not separately scored. Faithfulness, legal correctness, completeness,
temporal correctness and source authenticity remain explicit null values:
this runner generates no answer and performs no legal adjudication.

## Smoke candidates are NOT legal gold

`make_smoke_dataset(corpus, out_path, limit=12)` accepts a corpus dictionary or
JSON path and returns the cases it writes. It selects the first eligible
parents in corpus order, up to the limit. Each question explicitly names the
Article and document ID and sends exact metadata filters. A parent needs an
existing document, a nonempty Article number and a child linked to that same
document. All ambiguous duplicate Article identities within a document are
skipped, even if the duplicate falls beyond the limit. Article identities are
Unicode-normalized, stripped and case-folded, matching retrieval filtering.
The same Article number in different documents is not ambiguous. Duplicate
parent/document IDs fail instead of inventing disambiguation.

Smoke cases use research mode, the generation date (not an effective-date
claim), actual parent IDs, `review_status=candidate`, and an explicit
mechanical-identity-only label. These easy exact-filter checks exercise wiring,
not semantic retrieval quality, applicability, legal reasoning, or legal
correctness. No generated dataset or fabricated legal gold is bundled here.

## Release gate

**Legal review is needed.** `reviewed_release` is false without expert-reviewed
cases. It also stays false when such labels are present: this tool deliberately
cannot certify a legal release from retrieval scores alone. The separate
`expert_reviewed_cases_present` flag is only an inventory fact. A release needs
independently approved legal coverage, acceptance thresholds, provenance and
temporal review, answer-quality assessment, and documented sign-off. Candidate
and synthetic results must never be advertised as measured legal performance.

## Tests

Run from the project root:

```bash
.venv/Scripts/python.exe -m pytest tests/test_evaluation.py -q
```

All fixtures are explicitly synthetic. Tests exercise the real
`PostgresRetriever` lexical adapter against a synthetic storage implementation;
they do not establish live PostgreSQL or dense-model quality. They cover metric
formulas, deduplication, null handling, bootstrap repeatability, intent/review
groups, conservative gates, invalid/mismatched gold, citation corruption,
retrieval failure propagation, candidate generation and ambiguity exclusion.
