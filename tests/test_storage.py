"""Real PostgreSQL integration tests; synthetic vectors test plumbing, not model quality."""
from copy import deepcopy
import os
from pathlib import Path
import uuid

import pytest
from dotenv import load_dotenv

from vn_law.ingestion import parse_pages
from vn_law.storage import PostgresStore


@pytest.fixture
def store():
    load_dotenv(Path(__file__).resolve().parents[1] / '.env')
    if not os.environ.get('VN_LAW_DATABASE_URL'):
        pytest.skip('VN_LAW_DATABASE_URL not configured for real PostgreSQL integration')
    schema = 'test_storage_' + uuid.uuid4().hex
    instance = PostgresStore(schema=schema)
    instance.init_schema()
    try:
        yield instance
    finally:
        from psycopg import sql
        with instance._connect() as conn:
            conn.execute(sql.SQL('DROP SCHEMA {} CASCADE').format(sql.Identifier(schema)))


@pytest.fixture
def corpus():
    doc = {'id': 'doc_fixture', 'title': 'Synthetic legal fixture', 'source_hash': 'fixture_hash',
           'source_path': 'fixture.pdf', 'verification_status': 'unverified'}
    parsed = parse_pages([{'page': 1, 'text': 'Điều 1. Phạm vi\n1. Văn bản thử nghiệm.\nĐiều 2. Áp dụng\n1. Nội dung mẫu.\n'}], doc)
    return {'schema_version': '1', 'release_id': 'release_a', 'documents': [doc],
            'parents': parsed['parents'], 'chunks': parsed['chunks'],
            'relationships': parsed['relationships'], 'review_queue': []}


def vectors(corpus):
    return [[1.0 if j == i else 0.0 for j in range(384)] for i, _ in enumerate(corpus['chunks'])]


def test_schema_idempotent_parent_rows_lexical_roundtrip(store, corpus):
    store.init_schema()
    result = store.publish(corpus)
    assert result['backend'] == 'postgresql-lexical-only'
    assert store.load_corpus() == corpus
    store.publish(corpus)
    counts = store.status()['counts']
    assert counts['legal_documents'] == 1
    assert counts['legal_chunks'] == len(corpus['parents']) + len(corpus['chunks'])
    with store._connect() as conn:
        rows = conn.execute("SELECT content, embedding, parent_chunk_id FROM legal_chunks WHERE provision_type='article_parent' ORDER BY id").fetchall()
        assert len(rows) == len(corpus['parents'])
        assert all(row[1:] == (None, None) for row in rows)
    assert store.dense_search(vectors(corpus)[0], corpus['release_id']) == []


def test_exact_cosine_and_bound_filters(store, corpus):
    matrix = vectors(corpus)
    store.publish(corpus, matrix, 'synthetic-model-v1')
    store.publish(corpus, matrix, 'synthetic-model-v1')
    hits = store.dense_search(matrix[0], corpus['release_id'])
    assert hits[0] == (corpus['chunks'][0]['id'], 1.0)
    assert len(hits) == len(corpus['chunks'])
    assert all(score == 0.0 for _, score in hits[1:])
    assert len(store.dense_search(matrix[0], corpus['release_id'], limit=1)) == 1
    assert store.dense_search(matrix[0], corpus['release_id'], document_id="' OR TRUE --") == []
    allowed = {c['id'] for c in corpus['chunks'] if c['article_number'] == '2'}
    assert {key for key, _ in store.dense_search(matrix[0], corpus['release_id'], article_number='2')} == allowed


def test_immutable_releases_metadata_and_models(store, corpus):
    matrix = vectors(corpus)
    store.publish(corpus, matrix, 'synthetic-model-v1')
    changed = deepcopy(corpus)
    changed['documents'][0]['verification_status'] = 'verified'
    with pytest.raises(ValueError, match='Immutable release'):
        store.publish(changed, matrix, 'synthetic-model-v1')
    with pytest.raises(ValueError, match='Immutable release'):
        store.publish(corpus, matrix, 'synthetic-model-v2')
    changed['release_id'] = 'release_b'
    changed['chunks'][0]['article_number'] = 'reviewed-label'
    reverse = list(reversed(matrix))
    store.publish(changed, reverse, 'synthetic-model-v2')
    assert store.load_corpus('release_a') == corpus
    assert store.load_corpus() == changed
    assert store.dense_search(matrix[0], 'release_a')[0][0] == corpus['chunks'][0]['id']
    assert store.dense_search(matrix[0], 'release_b')[0][0] == corpus['chunks'][-1]['id']
    assert store.dense_search(reverse[0], 'release_b', article_number='reviewed-label')[0][0] == corpus['chunks'][0]['id']
    with store._connect() as conn:
        assert conn.execute('SELECT verification_status FROM legal_documents').fetchone()[0] == 'unverified'


def test_failed_publication_rolls_back_rows_and_active_pointer(store, corpus):
    store.publish(corpus)
    changed = deepcopy(corpus)
    changed['release_id'] = 'bad_release'
    changed['documents'].append({'id': 'new_document', 'title': 'Temporary'})
    changed['chunks'][-1]['original_text'] = 'Different source text under same ID'
    with pytest.raises(ValueError, match='Chunk ID reused'):
        store.publish(changed)
    assert store.load_corpus() == corpus
    assert store.status()['counts']['legal_documents'] == 1
    assert store.status()['counts']['corpus_releases'] == 1
    with pytest.raises(ValueError, match='not found'):
        store.load_corpus('bad_release')


@pytest.mark.parametrize('bad', [[0.] * 384, [1.] * 383, [float('nan')] * 384])
def test_invalid_vectors(store, corpus, bad):
    with pytest.raises(ValueError):
        store.publish(corpus, [bad] * len(corpus['chunks']), 'synthetic')
    assert store.status()['counts']['corpus_releases'] == 0


def test_source_version_collision_and_dangling_links(store, corpus):
    store.publish(corpus)
    changed = deepcopy(corpus)
    changed['release_id'] = 'other'
    changed['documents'][0]['source_hash'] = 'different'
    with pytest.raises(ValueError, match='distinct source version'):
        store.publish(changed)
    changed = deepcopy(corpus)
    changed['chunks'][0]['parent_id'] = 'absent'
    with pytest.raises(ValueError, match='Dangling'):
        store.publish(changed)


def test_release_membership_and_embedding_immutability(store, corpus):
    matrix = vectors(corpus)
    store.publish(corpus, matrix, 'synthetic')
    with pytest.raises(ValueError, match='embeddings differ'):
        store.publish(corpus, list(reversed(matrix)), 'synthetic')
    subset = deepcopy(corpus)
    subset['release_id'] = 'subset'
    subset['chunks'] = subset['chunks'][:1]
    store.publish(subset, matrix[:1], 'synthetic')
    assert len(store.dense_search(matrix[0], 'subset')) == 1
    assert len(store.dense_search(matrix[0], 'release_a')) == len(corpus['chunks'])
    with store._connect() as conn:
        assert conn.execute('SELECT count(*) FROM legal_chunks WHERE embedding IS NOT NULL').fetchone()[0] == len(corpus['chunks'])
    assert store.status()['vectors'] == 1


def test_schema_identifier_rejected():
    with pytest.raises(ValueError, match='schema identifier'):
        PostgresStore(dsn='unused', schema='public; DROP SCHEMA public')
