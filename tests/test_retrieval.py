"""Synthetic retrieval fixtures, NOT Vietnamese legal authorities or legal advice."""
import json
import unicodedata

import pytest

from vn_law import retrieval as r


@pytest.fixture
def corpus():
    doc = {'id': 'synthetic-doc', 'title': 'SYNTHETIC TEST DOCUMENT', 'document_number': '12/2020/QH14',
           'source_path': 'synthetic.pdf', 'source_hash': 'synthetic-hash', 'collected_at': '2024-01-01',
           'verification_status': 'unverified', 'validity_verified': False,
           'effective_date': None, 'expiry_date': None}
    parents, chunks = [], []
    for article, text in [('1', 'SYNTHETIC quyền sở hữu. Theo Điều 2 Luật này.'),
                          ('2', 'SYNTHETIC điều kiện đăng ký quyền sở hữu.'),
                          ('10', 'SYNTHETIC bảo vệ môi trường.')]:
        pid = 'p' + article
        parent = {'id': pid, 'document_id': doc['id'], 'article_number': article,
                  'heading': 'SYNTHETIC ' + article, 'text': text, 'chapter': None, 'section': None,
                  'start_page': 1, 'end_page': 2, 'source_spans': [{'page': 1, 'start': 0, 'end': len(text)}]}
        parents.append(parent)
        for clause in ('1', '2'):
            chunks.append({'id': pid + 'c' + clause, 'parent_id': pid, 'document_id': doc['id'],
                           'provision_id': pid + ':' + clause, 'article_number': article,
                           'clause_number': clause, 'point_number': None,
                           'original_text': text, 'embedding_text': text,
                           'start_page': 1, 'end_page': 2, 'source_spans': parent['source_spans'],
                           'sequence_index': len(chunks), 'chunk_level': 'clause'})
    return {'schema_version': '1', 'release_id': 'synthetic-release', 'documents': [doc],
            'parents': parents, 'chunks': chunks, 'relationships': [], 'review_queue': []}


def make(tmp_path, corpus, dense=False):
    path = tmp_path / 'corpus.json'
    path.write_text(json.dumps(corpus, ensure_ascii=False), encoding='utf-8')
    manifest = r.build_index(path, tmp_path / 'index', dense=dense)
    return r.Retriever(path, tmp_path / 'index'), manifest, path


def verify(corpus):
    corpus['documents'][0].update(verification_status='verified', validity_verified=True,
                                  effective_date='2020-01-01', expiry_date='2025-01-01',
                                  validity_evidence=['SYNTHETIC reviewed evidence'], reviewed_as_of='2024-12-31')


def test_unicode_and_real_bm25():
    assert r.tokenize(unicodedata.normalize('NFD', 'Đất ĐAI')) == ['đất', 'đai']
    assert r.tokenize('Đất ĐAI', True) == ['dat', 'dai']
    bm = r.BM25([['đất'], ['đất', 'đất', 'khác'], ['khác'] * 10])
    assert set(bm.rank(['đất'], {0, 1, 2})) == {0, 1}
    assert bm.rank(['đất'], {1}) == [1]
    assert bm.rank(['unknown'], {0, 1}) == []


def test_exact_filters_and_parent_expansion(tmp_path, corpus):
    retriever, manifest, _ = make(tmp_path, corpus)
    result = retriever.search('khoản 2 Điều 1 của 12/2020/QH14')
    assert manifest['backend'] == result['backend'] == 'lexical-only'
    assert len(result['hits']) == 1
    hit = result['hits'][0]
    assert hit['chunk']['clause_number'] == '2'
    assert hit['parent'] == corpus['parents'][0]
    assert hit['validity'] == 'unknown'
    assert 'synthetic-hash' in hit['citation'] and 'trang 1–2' in hit['citation']
    assert not retriever.search('Điều 1', article_number='10')['hits']
    assert not retriever.search('Điều 1', document_id='absent')['hits']
    assert not retriever.search('Điều 1 của 13/2020/QH14')['hits']


def test_folded_retrieval_dedup_and_no_results(tmp_path, corpus):
    retriever, _, _ = make(tmp_path, corpus)
    result = retriever.search('quyen so huu', top_k=2)
    assert len(result['hits']) == 2
    assert len({h['parent']['id'] for h in result['hits']}) == 2
    assert not retriever.search('zzzzzz')['hits']
    assert result['latency_ms'] >= 0


def test_folded_index_optional(tmp_path, corpus, monkeypatch):
    monkeypatch.setenv('VN_LAW_FOLDED_INDEX', '0')
    retriever, m, _ = make(tmp_path, corpus)
    assert m['lexical_config']['folded'] is False
    assert retriever.folded is None


@pytest.mark.parametrize('when,expected', [('2019-12-31', 0), ('2020-01-01', 1),
                                         ('2024-12-31', 1), ('2025-01-01', 0)])
def test_verified_boundaries(tmp_path, corpus, when, expected):
    verify(corpus)
    retriever, _, _ = make(tmp_path, corpus)
    result = retriever.search('Điều 1', mode='verified', as_of_date=when)
    assert len(result['hits']) == expected
    if expected:
        assert result['hits'][0]['validity'] == 'verified'


@pytest.mark.parametrize('missing', ['validity_evidence', 'reviewed_as_of', 'effective_date'])
def test_verified_requires_evidence_and_review_coverage(tmp_path, corpus, missing):
    verify(corpus)
    corpus['documents'][0].pop(missing)
    retriever, _, _ = make(tmp_path, corpus)
    assert not retriever.search('Điều 1', mode='verified', as_of_date='2024-01-01')['hits']


def test_no_forever_active_and_unverified_source(tmp_path, corpus):
    verify(corpus)
    corpus['documents'][0]['expiry_date'] = None
    retriever, _, _ = make(tmp_path, corpus)
    assert not retriever.search('Điều 1', mode='verified', as_of_date='2026-01-01')['hits']
    corpus['documents'][0]['verification_status'] = 'unverified'
    retriever, _, _ = make(tmp_path, corpus)
    assert not retriever.search('Điều 1', mode='verified', as_of_date='2024-01-01')['hits']


def test_provision_override_never_inherits_missing_evidence(tmp_path, corpus):
    verify(corpus)
    corpus['documents'][0]['provision_validity'] = {'p1': {'validity_verified': True}}
    retriever, _, _ = make(tmp_path, corpus)
    assert not retriever.search('Điều 1', mode='verified', as_of_date='2024-01-01')['hits']
    assert retriever.search('Điều 2', mode='verified', as_of_date='2024-01-01')['hits']


def test_unresolved_review_blocks_applicability(tmp_path, corpus):
    verify(corpus)
    corpus['review_queue'] = [{'document_id': 'synthetic-doc', 'status': 'pending'}]
    retriever, _, _ = make(tmp_path, corpus)
    assert not retriever.search('Điều 1', mode='verified', as_of_date='2024-01-01')['hits']
    assert retriever.search('Điều 1', as_of_date='2024-01-01')['hits'][0]['validity'] == 'unknown'


@pytest.mark.parametrize('change', ['release', 'content', 'lexical', 'config'])
def test_manifest_refuses_mismatch(tmp_path, corpus, change):
    _, _, path = make(tmp_path, corpus)
    if change in ('release', 'content'):
        corpus['release_id' if change == 'release' else 'schema_version'] = 'CHANGED'
        path.write_text(json.dumps(corpus), encoding='utf-8')
    elif change == 'lexical':
        (tmp_path / 'index' / 'lexical.json').write_text('{}')
    else:
        manifest_path = tmp_path / 'index' / 'manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        manifest['lexical_config']['k1'] = 3
        manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='mismatch'):
        r.Retriever(path, tmp_path / 'index')


def test_safe_explicit_cross_reference_and_parser_schema(tmp_path, corpus):
    corpus['relationships'] = [{'source_parent_id': 'p1', 'target_article_number': '2',
                                'target_document_number': None, 'type': 'references',
                                'evidence': 'Theo Điều 2 Luật này.', 'verified': False}]
    retriever, _, _ = make(tmp_path, corpus)
    related = retriever.search('Điều 1')['hits'][0]['related']
    assert len(related) == 1 and related[0]['parent']['id'] == 'p2'
    assert related[0]['document']['id'] == 'synthetic-doc'
    assert 'Điều 2' in related[0]['citation']


@pytest.mark.parametrize('alteration', [{'target_document_number': 'other'},
                                       {'explicit': False}, {'evidence': 'Theo Điều 2.'}])
def test_unsafe_cross_reference_stays_unresolved(tmp_path, corpus, alteration):
    corpus['relationships'] = [{'source_parent_id': 'p1', 'target_article_number': '2',
                                'target_document_number': None, 'explicit': True,
                                'evidence': 'Theo Điều 2 Luật này.', **alteration}]
    retriever, _, _ = make(tmp_path, corpus)
    result = retriever.search('Điều 1')
    assert not result['hits'][0]['related']
    assert any('Unresolved cross-reference' in w for w in result['warnings'])


def test_dense_failure_is_explicit_not_fake(tmp_path, corpus, monkeypatch):
    def unavailable():
        raise ImportError('synthetic dependency failure')
    monkeypatch.setattr(r, '_model_config', unavailable)
    retriever, manifest, _ = make(tmp_path, corpus, dense=True)
    assert manifest['dense'] is False
    assert not (tmp_path / 'index' / 'dense.npy').exists()
    assert any('synthetic dependency failure' in w for w in retriever.search('Điều 1')['warnings'])


def test_actual_registry_selection_without_download():
    pytest.importorskip('fastembed')
    from fastembed import TextEmbedding
    supported = {m['model'] for m in TextEmbedding.list_supported_models()}
    config = r._model_config()
    assert config['name'] in supported
    assert config['name'] == (r.PREFERRED_MODEL if r.PREFERRED_MODEL in supported else r.FALLBACK_MODEL)
    assert config['query_prefix'] == ('query: ' if config['name'] == r.PREFERRED_MODEL else '')


def test_rerank_unavailable_clean_degradation(tmp_path, corpus, monkeypatch):
    pytest.importorskip('fastembed')
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    monkeypatch.setattr(TextCrossEncoder, 'list_supported_models', lambda: [])
    retriever, _, _ = make(tmp_path, corpus)
    result = retriever.search('Điều 1', rerank=True)
    assert result['hits']
    assert any('Reranking unavailable' in w for w in result['warnings'])


def test_synthetic_dense_wiring_rrf_and_corruption(tmp_path, corpus, monkeypatch):
    """Fake encoder ONLY for deterministic plumbing tests; not model quality evidence."""
    np = pytest.importorskip('numpy')
    pytest.importorskip('fastembed')
    calls = []

    class SyntheticEncoder:
        def embed(self, texts, **kwargs):
            texts = list(texts)
            calls.append(texts)
            return [np.array([1.0, float('môi trường' in t)] + [0.0] * 382, dtype=np.float32) for t in texts]

    monkeypatch.setattr(r, '_encoder', lambda config, **kwargs: SyntheticEncoder())
    retriever, manifest, path = make(tmp_path, corpus, dense=True)
    assert manifest['dense'] is True
    assert manifest['model']['normalization'] == 'l2'
    assert np.load(tmp_path / 'index' / 'dense.npy', allow_pickle=False).shape == (6, 384)
    result = retriever.search('môi trường', top_k=3)
    assert result['backend'] == 'hybrid'
    assert result['hits'][0]['parent']['id'] == 'p10'
    assert len({h['parent']['id'] for h in result['hits']}) == len(result['hits'])
    assert calls[-1] == [manifest['model']['query_prefix'] + 'môi trường']
    matrix_path = tmp_path / 'index' / 'dense.npy'
    matrix_path.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='checksum mismatch'):
        r.Retriever(path, tmp_path / 'index')


def test_synthetic_dense_model_pin_and_missing_matrix(tmp_path, corpus, monkeypatch):
    """Synthetic vectors exercise artifact checks, not actual semantic inference."""
    np = pytest.importorskip('numpy')
    pytest.importorskip('fastembed')

    class SyntheticEncoder:
        def embed(self, texts, **kwargs):
            return [np.array([1.0] + [0.0] * 383) for _ in texts]

    monkeypatch.setattr(r, '_encoder', lambda config, **kwargs: SyntheticEncoder())
    _, _, path = make(tmp_path, corpus, dense=True)
    (tmp_path / 'index' / 'dense.npy').unlink()
    result = r.Retriever(path, tmp_path / 'index').search('Điều 1')
    assert result['backend'] == 'lexical-only'
    assert any('matrix missing' in w for w in result['warnings'])
    manifest_path = tmp_path / 'index' / 'manifest.json'
    manifest = json.loads(manifest_path.read_bytes())
    manifest['model']['query_prefix'] = 'wrong: '
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='configuration/runtime mismatch'):
        r.Retriever(path, tmp_path / 'index')


def test_input_validation_and_query_date(tmp_path, corpus):
    retriever, _, _ = make(tmp_path, corpus)
    for kwargs in ({'top_k': 0}, {'top_k': 51}, {'mode': 'unsafe'}, {'as_of_date': 'bad'}):
        with pytest.raises(ValueError):
            retriever.search('Điều 1', **kwargs)
    with pytest.raises(ValueError):
        retriever.search('')
    result = retriever.search('Điều 1 ngày 2024-01-01')
    assert result['as_of_date'] == '2024-01-01'
    assert result['intent'] == 'temporal'


def test_cross_document_provenance_rejected(tmp_path, corpus):
    corpus['chunks'][0]['document_id'] = 'missing'
    with pytest.raises(ValueError, match='provenance'):
        make(tmp_path, corpus)


class SyntheticStore:
    """Storage protocol double, NOT PostgreSQL integration evidence."""
    def __init__(self, corpus):
        self.corpus = corpus
        self.calls = []
        self.model_name = None

    def load_corpus(self, release_id=None):
        assert release_id in (None, self.corpus['release_id'])
        return self.corpus

    def status(self):
        return {'release_id': self.corpus['release_id'], 'model_name': self.model_name}

    def dense_search(self, query_vector, release_id, limit=50,
                     document_id=None, article_number=None):
        self.calls.append((query_vector, release_id, limit, document_id, article_number))
        return [('p10c1', .95), ('p1c1', .5)]

    def publish(self, corpus, vectors, model_name):
        self.published = (corpus, vectors, model_name)
        return {'release_id': corpus['release_id']}


def test_postgres_lexical_parity_and_full_parent(tmp_path, corpus):
    offline, _, _ = make(tmp_path, corpus)
    pg = r.PostgresRetriever(SyntheticStore(corpus))
    for question in ('quyen so huu', 'Điều 1', 'khoản 2 Điều 1', 'zzzzzz'):
        assert pg.search(question)['hits'] == offline.search(question)['hits']
    assert pg.matrix is None


def test_postgres_dense_only_calls_store_and_local_encoder(tmp_path, corpus, monkeypatch):
    np = pytest.importorskip('numpy')
    pytest.importorskip('fastembed')
    calls = []

    class SyntheticEncoder:
        def embed(self, texts, **kwargs):
            return [np.array([1.] + [0.] * 383) for _ in texts]

    def encoder(config, **kwargs):
        calls.append(kwargs)
        return SyntheticEncoder()

    monkeypatch.setattr(r, '_encoder', encoder)
    _, manifest, path = make(tmp_path, corpus, dense=True)
    store = SyntheticStore(corpus)
    r.publish_index(path, tmp_path / 'index', store)
    assert set(store.published[1]) == set(manifest['chunk_ids'])
    assert all(len(v) == 384 for v in store.published[1].values())
    assert store.published[2] == manifest['model']['name']
    # Production does not need either local artifact after publishing.
    (tmp_path / 'index' / 'dense.npy').unlink()
    (tmp_path / 'index' / 'lexical.json').unlink()
    monkeypatch.setattr(np, 'load', lambda *a, **k: pytest.fail('production np.load'))
    pg = r.PostgresRetriever(store, tmp_path / 'index')
    result = pg.search('zzzzzz')
    assert result['backend'] == 'hybrid'
    assert result['hits'][0]['parent']['id'] == 'p10'
    assert calls[-1] == {'local_files_only': True}
    assert store.calls[-1][1] == corpus['release_id']
    result = pg.search('zzzzzz', document_id='synthetic-doc', article_number='1')
    assert [h['parent']['id'] for h in result['hits']] == ['p1']
    assert store.calls[-1][3:] == ('synthetic-doc', '1')


def test_postgres_no_local_fallback_on_db_failure(corpus):
    store = SyntheticStore(corpus)
    def broken(release_id=None):
        raise ConnectionError('synthetic PostgreSQL outage')
    store.load_corpus = broken
    with pytest.raises(ConnectionError):
        r.PostgresRetriever(store)


def test_postgres_manifest_mismatch(tmp_path, corpus):
    make(tmp_path, corpus)
    corpus['parents'][0]['text'] += ' CHANGED'
    with pytest.raises(ValueError, match='content mismatch'):
        r.PostgresRetriever(SyntheticStore(corpus), tmp_path / 'index')


def test_postgres_dense_error_explicit_and_validity_filters(corpus, monkeypatch):
    np = pytest.importorskip('numpy')
    pytest.importorskip('fastembed')
    store = SyntheticStore(corpus)
    store.model_name = r._model_config()['name']
    pg = r.PostgresRetriever(store)
    monkeypatch.setattr(pg, '_query_vector', lambda question: np.ones(384))
    assert not pg.search('Điều 1', mode='verified')['hits']
    assert not store.calls
    def broken(*args, **kwargs):
        raise ConnectionError('synthetic pgvector outage')
    store.dense_search = broken
    result = pg.search('quyền')
    assert result['backend'] == 'lexical-only'
    assert any('pgvector outage' in w for w in result['warnings'])


def test_wrong_dimension_never_published(tmp_path, corpus, monkeypatch):
    np = pytest.importorskip('numpy')
    pytest.importorskip('fastembed')
    class WrongEncoder:
        def embed(self, texts, **kwargs):
            return [np.ones(2) for _ in texts]
    monkeypatch.setattr(r, '_encoder', lambda *a, **k: WrongEncoder())
    _, manifest, _ = make(tmp_path, corpus, dense=True)
    assert not manifest['dense']
    assert any('384-dimensional' in w for w in manifest['warnings'])


def test_publish_lexical_and_missing_dense(tmp_path, corpus, monkeypatch):
    _, _, path = make(tmp_path, corpus)
    store = SyntheticStore(corpus)
    r.publish_index(path, tmp_path / 'index', store)
    assert store.published == (corpus, None, None)
    np = pytest.importorskip('numpy')
    pytest.importorskip('fastembed')
    class SyntheticEncoder:
        def embed(self, texts, **kwargs):
            return [np.ones(384) for _ in texts]
    monkeypatch.setattr(r, '_encoder', lambda *a, **k: SyntheticEncoder())
    make(tmp_path, corpus, dense=True)
    (tmp_path / 'index' / 'dense.npy').unlink()
    with pytest.raises(ValueError, match='Cannot publish declared dense'):
        r.publish_index(path, tmp_path / 'index', store)


def test_real_dense_smoke_opt_in(tmp_path, corpus, monkeypatch):
    """Real model on labelled SYNTHETIC text; NOT a legal retrieval quality eval."""
    import os
    import time
    from pathlib import Path
    if os.environ.get('VN_LAW_RUN_REAL_DENSE') != '1':
        pytest.skip('opt-in real model download/build')
    output = Path(os.environ.get('VN_LAW_DENSE_REPORT_DIR', str(tmp_path)))
    output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    offline, manifest, _ = make(output, corpus, dense=True)
    import socket
    def no_network(*args, **kwargs):
        raise AssertionError('Query attempted external network access')
    monkeypatch.setattr(socket.socket, 'connect', no_network)
    monkeypatch.setattr(socket, 'create_connection', no_network)
    result = offline.search('bảo vệ môi trường', top_k=1)
    report = {'synthetic_fixture': True, 'legal_quality_evaluation': False,
              'model': manifest['model'], 'dimension': manifest.get('dimension'),
              'dense': manifest['dense'], 'warnings': result['warnings'],
              'query_backend': result['backend'],
              'top_parent_id': result['hits'][0]['parent']['id'] if result['hits'] else None,
              'elapsed_seconds': time.perf_counter() - start}
    (output / 'real_dense_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    assert manifest['dense'], manifest['warnings']
    assert manifest['dimension'] == 384
    assert result['backend'] == 'hybrid', result['warnings']
    assert result['hits'][0]['parent']['id'] == 'p10'
