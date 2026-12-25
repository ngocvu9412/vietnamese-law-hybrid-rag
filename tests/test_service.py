"""Synthetic DB snapshots only: no local corpus, network, models, or live DB."""
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pytest
from pydantic import ValidationError

from vn_law import answering, retrieval, service, storage
from vn_law.service import MemoryCache, Question, Service


def corpus(release):
    return {'schema_version': 1, 'release_id': release,
            'documents': [{'id': 'doc', 'title': release, 'source_path': 'PRIVATE_PATH'}],
            'parents': [{'id': 'parent', 'document_id': 'doc', 'text': 'quy định pháp luật',
                         'article_number': '1'}],
            'chunks': [{'id': 'chunk', 'document_id': 'doc', 'parent_id': 'parent',
                        'original_text': 'quy định pháp luật', 'article_number': '1'}],
            'relationships': [], 'review_queue': []}


@pytest.fixture
def setup(monkeypatch, tmp_path):
    class Store:
        def __init__(self):
            self.active = 'r1'
            self.loads = 0
            self.checks = 0
            self.fail = False

        def load_corpus(self, release_id=None):
            self.loads += 1
            if self.fail:
                raise RuntimeError('synthetic load failure')
            return corpus(release_id or self.active)

        def status(self):
            self.checks += 1
            return {'release_id': self.active, 'active_release_id': self.active, 'model_name': None}

    store = Store()
    monkeypatch.setattr(storage, 'PostgresStore', lambda: store)
    calls = []

    def answer(question, evidence, generate=False):
        calls.append((question, evidence, generate))
        return {'status': 'answered', 'release_id': evidence['release_id'],
                'answer': 'PRIVATE_ANSWER', 'usage': {'total_tokens': 7}}

    monkeypatch.setattr(answering, 'answer', answer)
    monkeypatch.delenv('VN_LAW_ALLOW_REMOTE', raising=False)
    app = Service(tmp_path)
    return app, store, calls


def test_single_snapshot_reused_and_local_manifest_ignored(setup, tmp_path):
    app, store, calls = setup
    assert app.corpus is app.retriever.corpus
    assert store.loads == 1
    question = Question(question='quy định')
    first = app.ask(question)
    (tmp_path / 'index').mkdir()
    (tmp_path / 'index' / 'manifest.json').write_text('not even JSON', encoding='utf-8')
    second = app.ask(question)
    assert not first['cache_hit'] and second['cache_hit']
    assert first['trace_id'] != second['trace_id']
    assert store.loads == 1
    assert len(calls) == 1
    assert first['evidence']['intent'] == 'semantic'
    assert first['evidence']['hits']
    assert not list(tmp_path.glob('*.sqlite*'))


def test_refresh_and_fresh_server_use_published_release(setup, tmp_path):
    app, store, calls = setup
    question = Question(question='quy định')
    assert app.ask(question)['evidence']['release_id'] == 'r1'
    old = app.retriever
    store.active = 'r2'
    response = app.ask(question)
    assert response['evidence']['release_id'] == 'r2'
    assert not response['cache_hit']
    assert app.retriever is not old
    assert app.corpus is app.retriever.corpus
    assert store.loads == 2
    assert app.ask(question)['cache_hit']
    assert store.loads == 2
    fresh = Service(tmp_path / 'fresh')
    assert fresh.corpus['release_id'] == 'r2'
    assert fresh.ask(question)['evidence']['release_id'] == 'r2'


def test_reload_failure_does_not_partially_replace_or_serve_stale_cache(setup):
    app, store, _ = setup
    question = Question(question='quy định')
    app.ask(question)
    old = app.retriever
    store.active, store.fail = 'r2', True
    with pytest.raises(RuntimeError, match='synthetic load failure'):
        app.ask(question)
    assert app.retriever is old
    assert app.corpus is old.corpus
    store.fail = False
    assert app.ask(question)['evidence']['release_id'] == 'r2'


def test_publish_during_initial_load_does_not_mix_corpora(setup, monkeypatch, tmp_path):
    _, store, _ = setup
    original = store.load_corpus

    def publish_after_load(release_id=None):
        loaded = original(release_id)
        store.active = 'r2'
        return loaded

    monkeypatch.setattr(store, 'load_corpus', publish_after_load)
    app = Service(tmp_path / 'racing')
    assert app.corpus is app.retriever.corpus
    assert app.corpus['release_id'] == 'r1'
    assert app.ask(Question(question='quy định'))['evidence']['release_id'] == 'r2'


def test_concurrent_refresh_builds_once(setup):
    app, store, _ = setup
    store.active = 'r2'
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: app.ask(Question(question='quy định')), range(2)))
    assert all(r['evidence']['release_id'] == 'r2' for r in results)
    assert store.loads == 2


def test_sources_refresh_and_hide_source_path(setup):
    app, store, _ = setup
    store.active = 'r2'
    assert app.sources() == [{'id': 'doc', 'title': 'r2'}]


@pytest.mark.parametrize(('text', 'explicit', 'expected', 'intent'), [
    ('quy định', None, None, 'semantic'),
    ('Điều 1', None, None, 'factoid'),
    ('quy định 2020-02-29', None, '2020-02-29', 'temporal'),
    ('quy định 2020-02-29', '2024-03-01', '2024-03-01', 'temporal'),
    ('quy định', '2024-03-01', '2024-03-01', 'temporal'),
])
def test_dates_and_intent(setup, text, explicit, expected, intent):
    app, _, _ = setup
    question = Question(question=text, as_of_date=explicit)
    evidence = app.ask(question)['evidence']
    assert evidence['as_of_date'] == (expected or date.today().isoformat())
    assert evidence['intent'] == intent
    assert app.ask(question)['cache_hit']
    if explicit:
        assert type(question.as_of_date) is date


def test_date_validation_and_multiple_dates(setup):
    app, _, _ = setup
    with pytest.raises(ValidationError):
        Question(question='quy định', as_of_date='2023-02-29')
    with pytest.raises(ValueError, match='Multiple dates'):
        app.ask(Question(question='2020-01-01 và 2021-01-01'))
    with pytest.raises(ValueError):
        app.ask(Question(question='quy định 2023-02-29'))
    assert app.ask(Question(question='2020-01-01 và 2021-01-01',
                            as_of_date='2022-01-01'))['evidence']['as_of_date'] == '2022-01-01'


def test_actual_date_cached_even_if_day_changes_during_search(setup, monkeypatch):
    app, _, calls = setup

    class Clock(date):
        current = date(2025, 1, 1)

        @classmethod
        def today(cls):
            return cls.current

    monkeypatch.setattr(service, 'date', Clock)
    monkeypatch.setattr(retrieval, 'date', Clock)
    search = app.retriever.search

    def midnight(**kwargs):
        assert kwargs['as_of_date'] is None
        Clock.current = date(2025, 1, 2)
        return search(**kwargs)

    monkeypatch.setattr(app.retriever, 'search', midnight)
    question = Question(question='quy định')
    assert app.ask(question)['evidence']['as_of_date'] == '2025-01-02'
    assert app.ask(question)['cache_hit']
    assert len(calls) == 1
    Clock.current = date(2025, 1, 3)
    monkeypatch.setattr(app.retriever, 'search', search)
    assert not app.ask(question)['cache_hit']


@pytest.mark.parametrize('change', [
    {'scope': 'other'}, {'question': 'pháp luật'}, {'as_of_date': '2020-01-01'},
    {'document_id': 'other'}, {'article_number': '2'}, {'mode': 'verified'},
    {'top_k': 2}, {'rerank': True}, {'generate': True},
    {'model': 'new-model'}, {'provider': 'https://synthetic.invalid'},
    {'prompt': 'new-prompt'}, {'schema': 'new-schema'},
])
def test_cache_identity_includes_all_request_and_generation_fields(setup, monkeypatch, change):
    app, _, calls = setup
    # Avoid optional model/reranker imports: this test checks identity, not inference.
    monkeypatch.setattr(app.retriever, '_rerank', lambda q, ranked, scores, warnings: (ranked, scores))
    app.ask(Question(question='quy định'))
    values = {'question': 'quy định'}
    scope = 'local'
    for key, value in change.items():
        if key == 'scope':
            scope = value
        elif key in ('model', 'provider'):
            monkeypatch.setenv('VN_LAW_LLM_MODEL' if key == 'model' else 'VN_LAW_LLM_BASE_URL', value)
        elif key == 'prompt':
            monkeypatch.setattr(answering, 'PROMPT_VERSION', value)
        elif key == 'schema':
            monkeypatch.setattr(service, 'SCHEMA_VERSION', value)
        else:
            values[key] = value
    monkeypatch.setenv('VN_LAW_ALLOW_REMOTE', '1')
    assert not app.ask(Question(**values), scope=scope)['cache_hit']
    assert len(calls) == 2


def test_remote_opt_in_checked_even_on_cache_hit(setup, monkeypatch):
    app, _, _ = setup
    monkeypatch.setenv('VN_LAW_ALLOW_REMOTE', '1')
    question = Question(question='quy định', generate=True)
    app.ask(question)
    monkeypatch.delenv('VN_LAW_ALLOW_REMOTE')
    with pytest.raises(ValueError, match='disabled'):
        app.ask(question)


def test_inflight_request_keeps_old_release_and_log_identity(setup, monkeypatch, tmp_path):
    app, store, _ = setup
    entered, resume = threading.Event(), threading.Event()
    original = answering.answer

    def blocked(question, evidence, generate=False):
        if evidence['release_id'] == 'r1':
            entered.set()
            assert resume.wait(5)
        return original(question, evidence, generate)

    monkeypatch.setattr(answering, 'answer', blocked)
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(app.ask, Question(question='quy định'))
        try:
            assert entered.wait(5)
            store.active = 'r2'
            current = pool.submit(app.ask, Question(question='quy định')).result(timeout=5)
            assert current['evidence']['release_id'] == 'r2'
        finally:
            resume.set()
        old = pending.result(timeout=5)
    assert old['evidence']['release_id'] == old['result']['release_id'] == 'r1'
    records = [json.loads(line) for line in (tmp_path / 'events.jsonl').read_text().splitlines()]
    assert next(r for r in records if r['trace_id'] == old['trace_id'])['release_id'] == 'r1'
    assert app.ask(Question(question='quy định'))['evidence']['release_id'] == 'r2'
    assert store.loads == 2


def test_logging_private_and_io_failure_is_nonfatal(setup, monkeypatch, tmp_path):
    app, _, _ = setup
    monkeypatch.setattr(answering, 'answer', lambda *a, **kw: {
        'status': 'answered', 'answer': 'PRIVATE_ANSWER',
        'usage': {'total_tokens': 7, 'prompt_tokens': 'PRIVATE_TOKEN', 'secret': 'PRIVATE_KEY'}})
    app.ask(Question(question='PRIVATE_QUERY'), scope='PRIVATE_PRINCIPAL')
    log = (tmp_path / 'events.jsonl').read_text()
    assert 'PRIVATE_' not in log
    assert json.loads(log)['usage'] == {'total_tokens': 7}
    (tmp_path / 'events.jsonl').unlink()
    (tmp_path / 'events.jsonl').mkdir()
    assert app.ask(Question(question='quy định'))['result']['status'] == 'answered'
    assert app.ask(Question(question='quy định'))['cache_hit']


@pytest.mark.parametrize('status', ['provider_error', 'failure', 'unavailable'])
def test_failures_not_cached(setup, monkeypatch, status):
    app, _, calls = setup
    original = answering.answer

    def failed(*args, **kwargs):
        result = original(*args, **kwargs)
        result['status'] = status
        return result

    monkeypatch.setattr(answering, 'answer', failed)
    for _ in range(2):
        assert not app.ask(Question(question='quy định'))['cache_hit']
    assert len(calls) == 2


def test_exception_releases_semaphore_and_locks(setup, monkeypatch):
    app, _, _ = setup
    original = app.retriever.search

    def fail(**kwargs):
        raise RuntimeError('PRIVATE_EXCEPTION')

    monkeypatch.setattr(app.retriever, 'search', fail)
    for _ in range(3):
        with pytest.raises(RuntimeError, match='PRIVATE_EXCEPTION'):
            app.ask(Question(question='quy định'))
    monkeypatch.setattr(app.retriever, 'search', original)
    assert app.ask(Question(question='quy định'))['evidence']['hits']
    assert 'PRIVATE_EXCEPTION' not in (app.output_dir / 'events.jsonl').read_text()


def test_busy_does_not_release_unacquired_slot(setup):
    app, _, _ = setup
    assert app.max_concurrency.acquire(False)
    assert app.max_concurrency.acquire(False)
    with pytest.raises(RuntimeError, match='busy'):
        app.ask(Question(question='quy định'))
    assert not app.max_concurrency.acquire(False)
    app.max_concurrency.release()
    app.max_concurrency.release()
    assert app.ask(Question(question='quy định'))['evidence']['hits']


def test_cache_ttl_replacement_capacity_and_isolation(monkeypatch):
    clock = [0]
    monkeypatch.setattr(service.time, 'monotonic', lambda: clock[0])
    cache = MemoryCache(ttl=10, limit=2)
    source = {'nested': [1]}
    cache.set('a', source)
    cache.set('b', source)
    cache.set('b', {'nested': [2]})
    assert cache.get('a') == {'nested': [1]}
    source['nested'].append(3)
    returned = cache.get('a')
    returned['nested'].append(4)
    assert cache.get('a') == {'nested': [1]}
    clock[0] = 10
    assert cache.get('a') is None
    cache.set('c', {})
    assert len(cache.items) == 1
    assert MemoryCache.key({'a': 1, 'b': 2}) == MemoryCache.key({'b': 2, 'a': 1})
