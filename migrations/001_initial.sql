-- Exact pgvector baseline; deliberately no approximate index.
CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;
CREATE TABLE IF NOT EXISTS legal_documents (
    id TEXT PRIMARY KEY,
    document_number TEXT,
    title TEXT NOT NULL,
    document_type TEXT,
    issuing_body TEXT,
    promulgated_at DATE,
    effective_from DATE,
    effective_to DATE,
    source_uri TEXT,
    source_file TEXT,
    source_sha256 TEXT,
    verification_status TEXT NOT NULL DEFAULT 'unverified',
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS legal_chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES legal_documents(id),
    parent_chunk_id TEXT REFERENCES legal_chunks(id),
    provision_type TEXT NOT NULL,
    part_number TEXT,
    chapter_number TEXT,
    section_number TEXT,
    article_number TEXT,
    clause_number TEXT,
    point_number TEXT,
    title TEXT,
    content TEXT NOT NULL,
    embedding_text TEXT NOT NULL,
    source_page_start INTEGER,
    source_page_end INTEGER,
    sequence_index INTEGER,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding public.vector(384),
    embedding_model TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK (provision_type <> 'article_parent' OR (parent_chunk_id IS NULL AND embedding IS NULL)),
    CHECK (provision_type = 'article_parent' OR parent_chunk_id IS NOT NULL)
);
CREATE INDEX IF NOT EXISTS legal_chunks_document_id_idx ON legal_chunks(document_id);
CREATE INDEX IF NOT EXISTS legal_chunks_parent_chunk_id_idx ON legal_chunks(parent_chunk_id);
CREATE INDEX IF NOT EXISTS legal_chunks_metadata_idx ON legal_chunks USING GIN(metadata);
CREATE TABLE IF NOT EXISTS corpus_releases (
    id TEXT PRIMARY KEY,
    corpus JSONB NOT NULL,
    model_name TEXT,
    dimension INTEGER CHECK (dimension IS NULL OR dimension = 384),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
-- Release-local metadata and embeddings prevent metadata reviews / new models
-- from silently changing an older release's searchable representation.
CREATE TABLE IF NOT EXISTS release_chunks (
    release_id TEXT NOT NULL REFERENCES corpus_releases(id),
    chunk_id TEXT NOT NULL REFERENCES legal_chunks(id),
    metadata JSONB NOT NULL,
    embedding public.vector(384),
    PRIMARY KEY (release_id, chunk_id)
);
CREATE TABLE IF NOT EXISTS active_corpus (
    singleton BOOLEAN PRIMARY KEY DEFAULT TRUE CHECK (singleton),
    release_id TEXT NOT NULL REFERENCES corpus_releases(id)
);
