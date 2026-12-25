"""Transactional PostgreSQL corpus releases and exact, release-pinned pgvector search.

Corpus IDs are immutable: changed metadata or encoder needs a new release ID.
Relational source rows are insert-only; release JSON preserves reviewed metadata.
No credentials are included in status or exception messages raised here.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re

DIMENSION = 384


def _vector(value):
    result = [float(x) for x in value]
    if len(result) != DIMENSION or not all(math.isfinite(x) for x in result):
        raise ValueError('Expected a finite 384-dimensional vector')
    norm = math.sqrt(sum(x * x for x in result))
    if not math.isfinite(norm) or norm == 0:
        raise ValueError('Vector must have finite nonzero norm')
    return '[' + ','.join(str(x / norm) for x in result) + ']'


class PostgresStore:
    def __init__(self, dsn=None, schema='public'):
        if not isinstance(schema, str) or not re.fullmatch(r'[a-z_][a-z0-9_]{0,62}', schema):
            raise ValueError('Invalid PostgreSQL schema identifier')
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).resolve().parents[2] / '.env', override=False)
        self._dsn = dsn or os.environ.get('VN_LAW_DATABASE_URL')
        if not self._dsn:
            raise ValueError('VN_LAW_DATABASE_URL is required')
        self.schema = schema

    def _connect(self):
        import psycopg
        from psycopg import sql
        conn = psycopg.connect(self._dsn)
        try:
            conn.execute(sql.SQL('SET search_path TO {}, public').format(sql.Identifier(self.schema)))
        except Exception:
            conn.close()
            raise
        return conn

    def init_schema(self):
        from psycopg import sql
        migration = Path(__file__).resolve().parents[2] / 'migrations' / '001_initial.sql'
        with self._connect() as conn:
            conn.execute(sql.SQL('CREATE SCHEMA IF NOT EXISTS {}').format(sql.Identifier(self.schema)))
            conn.execute(migration.read_text(encoding='utf-8'))
        return self.status()

    def publish(self, corpus: dict, vectors=None, model_name=None) -> dict:
        from psycopg.types.json import Jsonb
        # Snapshot caller-owned structures and reject non-JSON / non-finite values.
        corpus = json.loads(json.dumps(corpus, ensure_ascii=False, allow_nan=False))
        for key in ('release_id', 'documents', 'parents', 'chunks'):
            if key not in corpus:
                raise ValueError('Missing corpus field: ' + key)
        release = corpus['release_id']
        if not isinstance(release, str) or not release:
            raise ValueError('A nonempty immutable release_id is required')
        docs = {x['id']: x for x in corpus['documents']}
        parents = {x['id']: x for x in corpus['parents']}
        children = {x['id']: x for x in corpus['chunks']}
        for key, rows in (('documents', docs), ('parents', parents), ('chunks', children)):
            if len(rows) != len(corpus[key]):
                raise ValueError('Duplicate IDs in ' + key)
        if parents.keys() & children.keys():
            raise ValueError('Parent and child IDs must be distinct')
        for row in parents.values():
            if row['document_id'] not in docs:
                raise ValueError('Parent references missing document')
        for row in children.values():
            if row['parent_id'] not in parents or row['document_id'] not in docs:
                raise ValueError('Dangling chunk provenance')
            if parents[row['parent_id']]['document_id'] != row['document_id']:
                raise ValueError('Cross-document child/parent link')
        encoded = {}
        if vectors is not None:
            if not isinstance(model_name, str) or not model_name.strip():
                raise ValueError('model_name is required for vectors')
            if isinstance(vectors, dict):
                if vectors.keys() != children.keys():
                    raise ValueError('Vector IDs must match all child IDs')
                encoded = {key: _vector(vectors[key]) for key in children}
            else:
                rows = list(vectors)
                if len(rows) != len(children):
                    raise ValueError('Embedding row count mismatch')
                encoded = {key: _vector(value) for key, value in zip(children, rows)}
        elif model_name is not None:
            raise ValueError('model_name requires vectors')
        with self._connect() as conn:
            # Serialize publishers within this schema, including first publication.
            conn.execute('SELECT pg_advisory_xact_lock(hashtext(%s))', ('vn_law.publish.' + self.schema,))
            existing = conn.execute('SELECT corpus, model_name FROM corpus_releases WHERE id=%s', (release,)).fetchone()
            if existing:
                if existing[0] != corpus or existing[1] != model_name:
                    raise ValueError('Immutable release differs; use a separate release_id')
                for key, vector in encoded.items():
                    equal = conn.execute('SELECT embedding = %s::public.vector FROM release_chunks WHERE release_id=%s AND chunk_id=%s',
                                         (vector, release, key)).fetchone()
                    if not equal or equal[0] is not True:
                        raise ValueError('Immutable release embeddings differ; use a separate release_id')
            else:
                for doc in docs.values():
                    old = conn.execute('SELECT source_sha256 FROM legal_documents WHERE id=%s', (doc['id'],)).fetchone()
                    if old and old[0] != doc.get('source_hash'):
                        raise ValueError('Document ID reused for distinct source version')
                    conn.execute('''INSERT INTO legal_documents
                        (id, document_number, title, document_type, issuing_body,
                         promulgated_at, effective_from, effective_to, source_uri, source_file,
                         source_sha256, verification_status, metadata)
                        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                        ON CONFLICT (id) DO NOTHING''',
                        (doc['id'], doc.get('document_number'), doc.get('title') or doc['id'],
                         doc.get('document_type'), doc.get('issuing_authority'), doc.get('promulgation_date'),
                         doc.get('effective_date'), doc.get('expiry_date'), doc.get('source_url'),
                         doc.get('source_path'), doc.get('source_hash'), doc.get('verification_status') or 'unverified', Jsonb(doc)))
                conn.execute('INSERT INTO corpus_releases (id,corpus,model_name,dimension) VALUES (%s,%s,%s,%s)',
                             (release, Jsonb(corpus), model_name, DIMENSION if vectors is not None else None))
                for is_parent, rows in ((True, parents), (False, children)):
                    for row in rows.values():
                        content = row['text'] if is_parent else row['original_text']
                        parent_id = None if is_parent else row['parent_id']
                        old = conn.execute('SELECT document_id,parent_chunk_id,content,provision_type FROM legal_chunks WHERE id=%s', (row['id'],)).fetchone()
                        kind = 'article_parent' if is_parent else row.get('chunk_level', 'text')
                        if not is_parent and kind == 'article_parent':
                            raise ValueError('Child cannot be an article_parent')
                        if old and old != (row['document_id'], parent_id, content, kind):
                            raise ValueError('Chunk ID reused for distinct source content or structure')
                        conn.execute('''INSERT INTO legal_chunks
                            (id,document_id,parent_chunk_id,provision_type,part_number,chapter_number,
                             section_number,article_number,clause_number,point_number,title,content,
                             embedding_text,source_page_start,source_page_end,sequence_index,metadata,embedding,embedding_model)
                            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::public.vector,%s)
                            ON CONFLICT (id) DO NOTHING''',
                            (row['id'], row['document_id'], parent_id, kind, row.get('part'), row.get('chapter'),
                             row.get('section'), row.get('article_number'), row.get('clause_number'), row.get('point_number'),
                             row.get('heading'), content, row.get('embedding_text', content), row.get('start_page'),
                             row.get('end_page'), row.get('sequence_index'), Jsonb(row), encoded.get(row['id']),
                             None if is_parent else model_name))
                        conn.execute('INSERT INTO release_chunks (release_id,chunk_id,metadata,embedding) VALUES (%s,%s,%s,%s::public.vector)',
                                     (release, row['id'], Jsonb(row), encoded.get(row['id'])))
            conn.execute('''INSERT INTO active_corpus (singleton,release_id) VALUES (TRUE,%s)
                            ON CONFLICT (singleton) DO UPDATE SET release_id=EXCLUDED.release_id''', (release,))
        return {'release_id': release, 'documents': len(docs), 'parents': len(parents),
                'chunks': len(children), 'vectors': len(encoded), 'model_name': model_name,
                'dimension': DIMENSION if vectors is not None else None,
                'backend': 'postgresql-pgvector' if encoded else 'postgresql-lexical-only',
                'dense': bool(encoded)}

    def load_corpus(self, release_id=None) -> dict:
        with self._connect() as conn:
            if release_id is None:
                row = conn.execute('SELECT r.corpus FROM corpus_releases r JOIN active_corpus a ON a.release_id=r.id WHERE a.singleton').fetchone()
            else:
                row = conn.execute('SELECT corpus FROM corpus_releases WHERE id=%s', (release_id,)).fetchone()
        if row is None:
            raise ValueError('Corpus release not found')
        return row[0]

    def dense_search(self, query_vector, release_id, limit=50, document_id=None, article_number=None):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError('limit must be a positive integer')
        vector = _vector(query_vector)
        with self._connect() as conn:
            release = conn.execute('SELECT model_name FROM corpus_releases WHERE id=%s', (release_id,)).fetchone()
            if not release:
                raise ValueError('Corpus release not found')
            if release[0] is None:
                return []
            # Release-local metadata is authoritative after review; never filter on
            # the original insert-only row's potentially outdated article labels.
            rows = conn.execute('''SELECT c.id, 1 - (r.embedding <=> %s::public.vector) AS score
                FROM release_chunks r JOIN legal_chunks c ON c.id=r.chunk_id
                WHERE r.release_id=%s AND c.provision_type <> 'article_parent'
                  AND r.embedding IS NOT NULL
                  AND (%s::text IS NULL OR c.document_id=%s)
                  AND (%s::text IS NULL OR r.metadata->>'article_number'=%s)
                ORDER BY r.embedding <=> %s::public.vector, c.id LIMIT %s''',
                (vector, release_id, document_id, document_id,
                 None if article_number is None else str(article_number),
                 None if article_number is None else str(article_number), vector, limit)).fetchall()
        return [(row[0], float(row[1])) for row in rows]

    def status(self):
        with self._connect() as conn:
            counts = {name: conn.execute('SELECT count(*) FROM ' + name).fetchone()[0]
                      for name in ('legal_documents', 'legal_chunks', 'corpus_releases', 'release_chunks')}
            active = conn.execute('''SELECT r.id,r.model_name,r.dimension,
                (SELECT count(*) FROM release_chunks rc WHERE rc.release_id=r.id AND rc.embedding IS NOT NULL)
                FROM active_corpus a JOIN corpus_releases r ON r.id=a.release_id WHERE a.singleton''').fetchone()
            extension = conn.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()
        return {'backend': 'postgresql-pgvector' if active and active[3] else 'postgresql-lexical-only',
                'schema': self.schema, 'counts': counts, 'active_release_id': active[0] if active else None,
                'release_id': active[0] if active else None,
                'model_name': active[1] if active else None, 'dimension': active[2] if active else None,
                'vectors': active[3] if active else 0, 'dense': bool(active and active[3]),
                'pgvector_version': extension[0] if extension else None}
