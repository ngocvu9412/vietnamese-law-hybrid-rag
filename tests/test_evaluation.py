"""All fixtures are SYNTHETIC plumbing tests, not legal authorities or gold data."""
import copy
import json
import math

import pytest

from vn_law import evaluation as e


@pytest.fixture
def corpus():
    return {'schema_version': '1', 'release_id': 'SYNTHETIC-release',
            'documents': [{'id': 'SYNTHETIC-doc', 'title': 'SYNTHETIC NOT LAW'}],
            'parents': [{'id': 'SYNTHETIC-p1', 'document_id': 'SYNTHETIC-doc',
                         'article_number': '1', 'text': 'SYNTHETIC text'}],
            'chunks': [{'id': 'SYNTHETIC-c1', 'parent_id': 'SYNTHETIC-p1',
                        'document_id': 'SYNTHETIC-doc', 'article_number': '1',
                        'original_text': 'SYNTHETIC text'}],
            'relationships': [], 'review_queue': []}


class SyntheticStore:
    """Exercises real PostgresRetriever lexical logic without a database/model."""
    def __init__(self, corpus):
        self.corpus = corpus

    def load_corpus(self, release_id=None):
        return copy.deepcopy(self.corpus)

    def status(self):
        return {'release_id': self.corpus['release_id'], 'model_name': None}


def case(**changes):
    return {'id': 'SYNTHETIC-case', 'query': 'SYNTHETIC Điều 1',
            'as_of_date': '2024-01-01', 'document_id': 'SYNTHETIC-doc',
            'article_number': '1', 'mode': 'research', 'category': 'factoid',
            'gold_parent_ids': ['SYNTHETIC-p1'], 'review_status': 'synthetic', **changes}


def dataset(tmp_path, cases):
    path = tmp_path / 'synthetic.jsonl'
    path.write_text(''.join(json.dumps(c) + '\n' for c in cases), encoding='utf-8')
    return path


def test_metrics_hand_calculated_binary_ranks():
    result = e.retrieval_metrics(['wrong', 'a', 'a', 'b'], ['a', 'b', 'c'])
    assert result['recall@3'] == pytest.approx(2 / 3)
    assert result['precision@3'] == pytest.approx(2 / 3)
    assert result['mrr@3'] == .5
    assert result['ndcg@3'] == pytest.approx((1 / math.log2(3) + .5) / (1 + 1 / math.log2(3) + .5))
    assert result['recall@1'] == 0
    assert result['precision@10'] == .2
    assert result['mrr@10'] == .5
    assert e.retrieval_metrics([], ['a'])['ndcg@5'] == 0
    assert all(v is None for v in e.retrieval_metrics(['a'], []).values())
    with pytest.raises(ValueError):
        e.retrieval_metrics([], [], [0])


def test_report_real_adapter_synthetic_store(tmp_path, corpus):
    path = dataset(tmp_path, [case(), case(id='SYNTHETIC-no-answer', query='SYNTHETIC Điều 9',
                                         article_number='9', gold_parent_ids=[],
                                         category='unanswerable', expected_abstention=True)])
    output = tmp_path / 'report.json'
    report = e.evaluate(path, output, SyntheticStore(corpus))
    assert report == json.loads(output.read_text(encoding='utf-8'))
    assert report['scope'] == 'mechanical_retrieval_only'
    assert report['reviewed_release'] is False
    assert report['review_counts']['synthetic'] == 2
    assert set(report['per_intent']) == {'factoid', 'unanswerable'}
    row, no_answer = report['cases']
    assert row['hits'][0]['parent']['id'] == 'SYNTHETIC-p1'
    assert row['metrics']['recall@1'] == 1
    assert row['latency_ms'] >= 0
    assert row['citation_membership'] == [{'parent_id': 'SYNTHETIC-p1', 'is_member': True}]
    assert row['metrics']['citation_membership_rate'] == 1
    assert all(v is None for v in row['quality'].values())
    assert no_answer['abstention'] is True
    assert no_answer['metrics']['abstention_accuracy'] == 1
    assert no_answer['metrics']['recall@1'] is None
    assert report['overall']['metrics']['recall@1']['n'] == 1
    assert report['overall']['metrics']['recall@1']['ci95'] == [1, 1]
    second = e.evaluate(path, output, SyntheticStore(corpus))
    assert report['overall'] == second['overall']


@pytest.mark.parametrize('status', ['candidate', 'expert_reviewed'])
def test_review_labels_do_not_certify_release(tmp_path, corpus, status):
    # Even the expert_reviewed label here is a synthetic validation fixture.
    report = e.evaluate(dataset(tmp_path, [case(review_status=status)]), tmp_path / 'r.json', SyntheticStore(corpus))
    assert report['review_counts'][status] == 1
    assert report['reviewed_release'] is False
    assert report['quality']['legal_correctness'] is None
    assert report['per_review_status'][status]['case_count'] == 1


@pytest.mark.parametrize('change', [
    {'review_status': 'approved'}, {'as_of_date': 'invalid'}, {'gold_parent_ids': ['missing']},
    {'document_id': 'wrong-document'}, {'article_number': '9'},
    {'expected_abstention': 'true'}, {'gold_parent_ids': []},
    {'gold_parent_ids': ['SYNTHETIC-p1', 'SYNTHETIC-p1']},
    {'release_id': 'wrong-release'}, {'mode': 'unsafe'}, {'query': ''},
])
def test_refuses_invalid_or_ungrounded_cases(tmp_path, corpus, change):
    output = tmp_path / 'r.json'
    with pytest.raises(ValueError):
        e.evaluate(dataset(tmp_path, [case(**change)]), output, SyntheticStore(corpus))
    assert not output.exists()


def test_duplicate_cases_and_missing_fields(tmp_path, corpus):
    for cases in ([case(), case()], [{'id': 'missing'}]):
        with pytest.raises(ValueError):
            e.evaluate(dataset(tmp_path, cases), tmp_path / 'r.json', SyntheticStore(corpus))


def test_empty_dataset_no_optimistic_scores(tmp_path, corpus):
    report = e.evaluate(dataset(tmp_path, []), tmp_path / 'r.json', SyntheticStore(corpus))
    assert report['reviewed_release'] is False
    assert report['overall']['case_count'] == 0
    assert report['overall']['metrics']['recall@5'] == {'mean': None, 'ci95': None, 'n': 0}


def test_bootstrap_nonconstant_is_deterministic():
    rows = [{'metrics': e.retrieval_metrics(ids, ['a'])} for ids in (['a'], [], ['x', 'a'])]
    assert e._summary(rows) == e._summary(rows)
    metric = e._summary(rows)['metrics']['recall@1']
    assert metric['mean'] == pytest.approx(1 / 3)
    assert metric['ci95'][0] <= metric['mean'] <= metric['ci95'][1]


def test_citation_corruption_not_legal_faithfulness(tmp_path, corpus, monkeypatch):
    original = e.PostgresRetriever.search
    def corrupt(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        result['hits'][0]['citation'] = 'SYNTHETIC invented citation'
        return result
    monkeypatch.setattr(e.PostgresRetriever, 'search', corrupt)
    report = e.evaluate(dataset(tmp_path, [case()]), tmp_path / 'r.json', SyntheticStore(corpus))
    row = report['cases'][0]
    assert row['metrics']['citation_membership_rate'] == 0
    assert row['quality']['faithfulness'] is None


def test_retrieval_failure_is_not_successful_abstention(tmp_path, corpus, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError('SYNTHETIC retrieval failure')
    monkeypatch.setattr(e.PostgresRetriever, 'search', fail)
    with pytest.raises(RuntimeError):
        e.evaluate(dataset(tmp_path, [case()]), tmp_path / 'r.json', SyntheticStore(corpus))
    assert not (tmp_path / 'r.json').exists()


def test_smoke_grounded_identity_candidates_and_roundtrip(tmp_path, corpus):
    path = tmp_path / 'smoke.jsonl'
    generated = e.make_smoke_dataset(corpus, path)
    assert len(generated) == 1
    row = generated[0]
    assert row['gold_parent_ids'] == ['SYNTHETIC-p1']
    assert row['document_id'] in row['query'] and 'Điều 1' in row['query']
    assert row['review_status'] == 'candidate'
    assert row['evaluation_scope'] == 'mechanical_identity_lookup_not_legal_gold'
    assert e.evaluate(path, tmp_path / 'r.json', SyntheticStore(corpus))['reviewed_release'] is False


def test_smoke_skips_all_ambiguous_articles_but_not_other_documents(tmp_path, corpus):
    corpus['parents'].append({**corpus['parents'][0], 'id': 'SYNTHETIC-duplicate', 'article_number': ' 1 '})
    corpus['documents'].append({'id': 'SYNTHETIC-other-doc'})
    corpus['parents'].append({**corpus['parents'][0], 'id': 'SYNTHETIC-other-parent', 'document_id': 'SYNTHETIC-other-doc'})
    corpus['chunks'].append({**corpus['chunks'][0], 'id': 'SYNTHETIC-other-chunk',
                             'parent_id': 'SYNTHETIC-other-parent', 'document_id': 'SYNTHETIC-other-doc'})
    rows = e.make_smoke_dataset(corpus, tmp_path / 's.jsonl')
    assert [r['gold_parent_ids'] for r in rows] == [['SYNTHETIC-other-parent']]
    assert rows[0]['document_id'] == 'SYNTHETIC-other-doc'


def test_smoke_limit_orphans_and_path_input(tmp_path, corpus):
    source = tmp_path / 'corpus.json'
    source.write_text(json.dumps(corpus), encoding='utf-8')
    assert len(e.make_smoke_dataset(source, tmp_path / 's.jsonl', limit=1)) == 1
    assert e.make_smoke_dataset(corpus, tmp_path / 's.jsonl', limit=0) == []
    corpus['chunks'] = []
    assert e.make_smoke_dataset(corpus, tmp_path / 's.jsonl') == []
    with pytest.raises(ValueError):
        e.make_smoke_dataset(corpus, tmp_path / 's.jsonl', limit=-1)
    with pytest.raises(ValueError):
        e.make_smoke_dataset(source, source)
    with pytest.raises(ValueError):
        e.evaluate(source, source, SyntheticStore(corpus))
