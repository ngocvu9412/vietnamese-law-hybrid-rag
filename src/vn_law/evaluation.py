"""Mechanical, release-pinned retrieval evaluation; never legal certification."""
from __future__ import annotations

from collections import Counter
from datetime import date
import hashlib
import json
import math
from pathlib import Path
import random
import time
import unicodedata

from .retrieval import PostgresRetriever, citation
from .storage import PostgresStore

CUTOFFS = (1, 3, 5, 10)
BOOTSTRAP_SEED = 1729
BOOTSTRAP_SAMPLES = 2000
REVIEW_STATUSES = ('expert_reviewed', 'candidate', 'synthetic')
UNKNOWN_QUALITY = dict.fromkeys(('faithfulness', 'legal_correctness', 'answer_completeness',
                                'temporal_correctness', 'source_authenticity'))


def _identity(value):
    return unicodedata.normalize('NFC', str(value)).strip().casefold()


def retrieval_metrics(ranked_ids, gold_ids, cutoffs=CUTOFFS):
    """Binary relevance, unique parents, precision denominator k; empty gold is N/A."""
    ranked = list(dict.fromkeys(ranked_ids))
    gold = set(gold_ids)
    values = {}
    for k in cutoffs:
        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError('cutoffs must be positive integers')
        relevant = [i for i, pid in enumerate(ranked[:k], 1) if pid in gold]
        ideal = sum(1 / math.log2(i + 1) for i in range(1, min(k, len(gold)) + 1))
        values.update({f'recall@{k}': len(relevant) / len(gold) if gold else None,
                       f'precision@{k}': len(relevant) / k if gold else None,
                       f'mrr@{k}': (1 / relevant[0] if relevant else 0.0) if gold else None,
                       f'ndcg@{k}': sum(1 / math.log2(i + 1) for i in relevant) / ideal if ideal else None})
    return values


def _summary(rows):
    keys = list(retrieval_metrics([], [])) + ['abstention_accuracy', 'citation_membership_rate']
    metrics = {}
    for key in keys:
        values = [r['metrics'][key] for r in rows if r['metrics'].get(key) is not None]
        n = len(values)
        if not n:
            metrics[key] = {'mean': None, 'ci95': None, 'n': 0}
            continue
        rng = random.Random(BOOTSTRAP_SEED)
        boot = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n
                      for _ in range(BOOTSTRAP_SAMPLES))
        metrics[key] = {'mean': sum(values) / n, 'ci95': [boot[49], boot[1949]], 'n': n}
    return {'case_count': len(rows), 'metrics': metrics}


def _load_cases(path):
    cases, seen = [], set()
    required = {'id', 'query', 'as_of_date', 'document_id', 'article_number', 'mode',
                'category', 'gold_parent_ids', 'review_status'}
    for line_number, line in enumerate(Path(path).read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
            if not isinstance(case, dict) or not required <= case.keys():
                raise ValueError('missing required fields')
            for key in ('id', 'query', 'category'):
                if not isinstance(case[key], str) or not case[key].strip():
                    raise ValueError(f'{key} must be nonempty text')
            if case['id'] in seen:
                raise ValueError('duplicate case id')
            if not isinstance(case['as_of_date'], str):
                raise ValueError('as_of_date must be an ISO date')
            date.fromisoformat(case['as_of_date'])
            for key in ('document_id', 'article_number'):
                if case[key] is not None and (not isinstance(case[key], str) or not case[key].strip()):
                    raise ValueError(f'{key} must be nonempty text or null')
            if case['mode'] not in ('research', 'verified') or case['review_status'] not in REVIEW_STATUSES:
                raise ValueError('invalid mode or review_status')
            gold = case['gold_parent_ids']
            if not isinstance(gold, list) or any(not isinstance(p, str) or not p for p in gold):
                raise ValueError('gold_parent_ids must be a list of nonempty IDs')
            if len(set(gold)) != len(gold):
                raise ValueError('duplicate gold parent IDs')
            if 'expected_abstention' in case and type(case['expected_abstention']) is not bool:
                raise ValueError('expected_abstention must be boolean')
            if not gold and case.get('expected_abstention') is not True:
                raise ValueError('empty gold requires expected_abstention=true')
        except (ValueError, TypeError) as exc:
            raise ValueError(f'Invalid evaluation case at line {line_number}: {exc}') from exc
        seen.add(case['id'])
        cases.append(case)
    return cases


def evaluate(dataset_path: Path, output_path: Path, store=None) -> dict:
    """Evaluate PostgresRetriever only; errors abort rather than become empty hits."""
    if Path(dataset_path).resolve() == Path(output_path).resolve():
        raise ValueError('Output must not overwrite the dataset')
    cases = _load_cases(dataset_path)
    retriever = PostgresRetriever(store if store is not None else PostgresStore())
    parents = retriever.parents
    for case in cases:
        if case.get('release_id') not in (None, retriever.corpus['release_id']):
            raise ValueError('Dataset/corpus release mismatch')
        for pid in case['gold_parent_ids']:
            if pid not in parents:
                raise ValueError(f'Unknown gold parent ID: {pid}')
            parent = parents[pid]
            if case['document_id'] is not None and parent['document_id'] != case['document_id']:
                raise ValueError('Gold parent/document mismatch')
            if case['article_number'] is not None and _identity(parent.get('article_number')) != _identity(case['article_number']):
                raise ValueError('Gold parent/article mismatch')
    rows = []
    for case in cases:
        started = time.perf_counter()
        result = retriever.search(case['query'], top_k=max(CUTOFFS), **{
            key: case[key] for key in ('as_of_date', 'document_id', 'article_number', 'mode')})
        latency = (time.perf_counter() - started) * 1000
        hits = result['hits']
        membership = []
        for hit in hits:
            parent, doc, chunk = hit['parent'], hit['document'], hit['chunk']
            canonical = parents.get(parent['id'])
            valid = (canonical == parent and doc == retriever.documents.get(parent['document_id'])
                     and chunk.get('parent_id') == parent['id']
                     and chunk.get('document_id') == parent['document_id']
                     and chunk in retriever.chunks
                     and hit.get('citation') == citation(doc, chunk))
            membership.append({'parent_id': parent['id'], 'is_member': bool(valid)})
        abstained = not hits  # Retrieval abstention proxy, not generated-answer safety.
        metrics = retrieval_metrics([h['parent']['id'] for h in hits], case['gold_parent_ids'])
        metrics['abstention_accuracy'] = (float(abstained == case['expected_abstention'])
                                          if 'expected_abstention' in case else None)
        metrics['citation_membership_rate'] = (sum(m['is_member'] for m in membership) / len(membership)
                                                if membership else None)
        rows.append({**case, 'hits': hits, 'latency_ms': latency,
                     'retriever_latency_ms': result.get('latency_ms'), 'abstention': abstained,
                     'predicted_intent': result.get('intent'), 'backend': result.get('backend'),
                     'warnings': result.get('warnings', []), 'citation_membership': membership,
                     'metrics': metrics, 'quality': UNKNOWN_QUALITY.copy()})
    counts = {status: sum(c['review_status'] == status for c in cases) for status in REVIEW_STATUSES}
    report = {'schema_version': 1, 'scope': 'mechanical_retrieval_only',
              'release_id': retriever.corpus['release_id'],
              'dataset_sha256': hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest(),
              'cutoffs': list(CUTOFFS),
              'bootstrap': {'seed': BOOTSTRAP_SEED, 'samples': BOOTSTRAP_SAMPLES,
                            'method': 'case-level percentile bootstrap, nearest-rank 95% interval'},
              'review_counts': counts, 'reviewed_release': False,
              'expert_reviewed_cases_present': counts['expert_reviewed'] > 0,
              'release_gate_reason': 'Legal review, coverage and acceptance criteria require independent approval; retrieval metrics cannot certify a release.',
              'limitations': ['Candidate and synthetic results are not evidence of legal performance.',
                              'Review labels are supplied assertions, not authenticated reviewer attestations.',
                              'Citation membership is provenance consistency, not entailment or legal correctness.',
                              'Empty hits are a retrieval-abstention proxy only; no answers are generated.',
                              'Bootstrap intervals measure sampled-case variability, not legal certainty.'],
              'overall': _summary(rows),
              'per_intent': {key: _summary([r for r in rows if r['category'] == key])
                             for key in sorted({r['category'] for r in rows})},
              'per_review_status': {key: _summary([r for r in rows if r['review_status'] == key])
                                    for key in REVIEW_STATUSES},
              'quality': UNKNOWN_QUALITY.copy(), 'cases': rows}
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    return report


def make_smoke_dataset(corpus, out_path, limit=12):
    """Write candidate identity lookups from actual supplied parents, not legal gold.

    Accept a corpus dictionary or JSON path. Preserve corpus order, skipping every
    ambiguous document/article identity, orphan, or parent without a linked child.
    """
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
        raise ValueError('limit must be a nonnegative integer')
    if isinstance(corpus, (str, Path)):
        if Path(corpus).resolve() == Path(out_path).resolve():
            raise ValueError('Output must not overwrite the corpus')
        corpus = json.loads(Path(corpus).read_text(encoding='utf-8'))
    docs = {d['id']: d for d in corpus['documents']}
    if len(docs) != len(corpus['documents']):
        raise ValueError('Duplicate document IDs')
    parents = corpus['parents']
    if len({p['id'] for p in parents}) != len(parents):
        raise ValueError('Duplicate parent IDs')
    identities = Counter((p['document_id'], _identity(p.get('article_number'))) for p in parents)
    children = {(c['parent_id'], c['document_id']) for c in corpus['chunks']}
    cases = []
    for parent in parents:
        if len(cases) >= limit:
            break
        did, article = parent['document_id'], parent.get('article_number')
        if (did not in docs or article is None or not str(article).strip()
                or identities[(did, _identity(article))] != 1
                or (parent['id'], did) not in children):
            continue
        cases.append({'id': 'smoke-' + parent['id'],
                      'query': f'Tra cứu nguyên văn Điều {article} trong văn bản có document_id {did}.',
                      'as_of_date': date.today().isoformat(), 'document_id': did,
                      'article_number': str(article), 'mode': 'research', 'category': 'factoid',
                      'gold_parent_ids': [parent['id']], 'review_status': 'candidate',
                      'expected_abstention': False, 'release_id': corpus['release_id'],
                      'evaluation_scope': 'mechanical_identity_lookup_not_legal_gold',
                      'date_basis': 'generation date; no assertion of legal applicability'})
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(''.join(json.dumps(c, ensure_ascii=False) + '\n' for c in cases), encoding='utf-8')
    return cases
