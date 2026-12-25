# Part 1 — Document ingestion, hybrid retrieval and evaluation

Learning reference: [AI Engineering from Scratch by rohitg00](https://github.com/rohitg00/ai-engineering-from-scratch). This independent, AI-assisted learning project applies selected lessons; it is not an official course solution or endorsement.

The following lesson identifiers refer to the curriculum used while building this project. Local Units 1–3 group lessons from upstream Phases 05 and 11. Optional lesson 05-19 (Subword Tokenization) is excluded.

| Upstream lesson | Topic | Application or learning outcome |
|---|---|---|
| 05-14 | Information Retrieval and Search | BM25, lexical matching, RRF, retrieval metrics |
| 05-22 | Embedding Models Deep Dive | Multilingual model selection, normalization and model compatibility |
| 05-23 | Chunking Strategies for RAG | Legal structure-aware children, full Article parents, contextual prefixes |
| 11-01 | Prompt Engineering | Evidence-only instructions, scope and uncertainty |
| 11-02 | Few-Shot and Chain-of-Thought | Task decomposition and prompting trade-offs; no claim of a deployed tree-of-thought agent |
| 11-03 | Structured Outputs | Typed answers, validation, bounded retries and evidence-ID checks |
| 11-04 | Embeddings | Dense vectors, cosine similarity and exact pgvector search |
| 11-05 | Context Engineering | Context budgets, complete-parent context and relevance filtering |
| 11-06 | RAG | Offline ingestion and online retrieval-to-answer pipeline |
| 11-07 | Advanced RAG | Hybrid retrieval, metadata filtering and parent expansion |
| 11-10 | Evaluation | Regression tests, ranking metrics and dataset limitations |
| 05-27 | LLM Evaluation Frameworks | Separating retrieval, citation validity, entailment and expert review; no calibrated LLM judge is claimed |
| 11-11 | Caching and Cost | Exact cache isolation, bounded requests and honest usage accounting |

## What this part delivers

A local legal-research prototype with PDF/OCR ingestion, traceable legal chunks, PostgreSQL/pgvector, BM25+dense fusion, source quotations, a Vietnamese UI/API, and evaluation tooling.

## What this part does not establish

Passing software tests does not establish legal accuracy. OCR, amendment history, effective dates, semantic faithfulness and expert-reviewed question sets need further validation. Optional advanced techniques are learning references, not a checklist of implemented features.
