"""Release-pinned, conservative legal retrieval (no generated legal evidence).

Dense models are selected from fastembed's actual registry. E5-small is preferred;
when unsupported, the ~0.22 GB multilingual MiniLM baseline is used, never an
English model or fabricated vector. MiniLM uses no prefixes; E5 uses query:/passage:.
VN_LAW_FOLDED_INDEX=0 disables the secondary accent-folded BM25 index at build time.
PostgresRetriever is the application backend; Retriever and .npy are offline tools.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date
from importlib.metadata import version
from pathlib import Path
import hashlib
import json
import math
import os
import re
import time
import unicodedata

INDEX_VERSION = 1
PREFERRED_MODEL = 'intfloat/multilingual-e5-small'
FALLBACK_MODEL = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
LEXICAL_CONFIG = {'tokenizer': 'unicode-nfc-word-v1', 'k1': 1.5, 'b': 0.75, 'rrf_k': 60}


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True).encode('utf-8')


def _fold(text: str) -> str:
    return ''.join(c for c in unicodedata.normalize('NFD', text.casefold().replace('đ', 'd'))
                   if unicodedata.category(c) != 'Mn')


def tokenize(text: str, folded: bool = False) -> list[str]:
    text = unicodedata.normalize('NFC', text).casefold()
    return re.findall(r'[^\W_]+', _fold(text) if folded else text, re.UNICODE)


def _identifier(value) -> str:
    return unicodedata.normalize('NFC', str(value or '')).strip().casefold()


class BM25:
    """Okapi BM25, positive Robertson IDF, deterministic tie ordering."""
    def __init__(self, token_lists: list[list[str]]):
        self.lengths = [len(t) for t in token_lists]
        self.avg = sum(self.lengths) / max(len(self.lengths), 1)
        self.postings = defaultdict(list)
        for i, tokens in enumerate(token_lists):
            for term, count in Counter(tokens).items():
                self.postings[term].append((i, count))

    def rank(self, tokens: list[str], allowed: set[int]) -> list[int]:
        scores = defaultdict(float)
        n = len(self.lengths)
        for term in set(tokens):
            entries = self.postings.get(term, [])
            idf = math.log(1 + (n - len(entries) + .5) / (len(entries) + .5))
            for i, tf in entries:
                if i in allowed:
                    norm = 1.5 * (.25 + .75 * self.lengths[i] / (self.avg or 1))
                    scores[i] += idf * tf * 2.5 / (tf + norm)
        return sorted(scores, key=lambda i: (-scores[i], i))


def _load_corpus(path: Path) -> tuple[dict, str]:
    raw = Path(path).read_bytes()
    corpus = json.loads(raw)
    _validate_corpus(corpus)
    return corpus, _hash(raw)


def _validate_corpus(corpus):
    for key in ('schema_version', 'release_id', 'documents', 'parents', 'chunks', 'relationships', 'review_queue'):
        if key not in corpus:
            raise ValueError(f'Missing corpus field: {key}')
    docs = {d['id']: d for d in corpus['documents']}
    parents = {p['id']: p for p in corpus['parents']}
    for key in ('documents', 'parents', 'chunks'):
        if len({r['id'] for r in corpus[key]}) != len(corpus[key]):
            raise ValueError(f'Duplicate IDs in {key}')
    for p in parents.values():
        if p['document_id'] not in docs:
            raise ValueError('Parent references missing document')
    for c in corpus['chunks']:
        if c['parent_id'] not in parents or c['document_id'] not in docs:
            raise ValueError('Dangling chunk provenance')
        if parents[c['parent_id']]['document_id'] != c['document_id']:
            raise ValueError('Cross-document child/parent link')


def _cache_dir() -> str:
    default = Path(__file__).resolve().parents[2] / 'output' / '.models'
    return str(Path(os.environ.get('VN_LAW_MODEL_CACHE', str(default))).resolve())


def _model_config() -> dict:
    from fastembed import TextEmbedding
    supported = {m['model']: m for m in TextEmbedding.list_supported_models()}
    name = PREFERRED_MODEL if PREFERRED_MODEL in supported else FALLBACK_MODEL
    if name not in supported:
        raise RuntimeError('No supported small multilingual embedding model in fastembed registry')
    if supported[name].get('dim') != 384:
        raise RuntimeError('Supported multilingual model must have exactly 384 dimensions')
    return {'name': name, 'fastembed_version': version('fastembed'),
            'registry': supported[name], 'query_prefix': 'query: ' if name == PREFERRED_MODEL else '',
            'passage_prefix': 'passage: ' if name == PREFERRED_MODEL else '',
            'normalization': 'l2', 'similarity': 'cosine', 'dtype': 'float32'}


def _encoder(config: dict, *, local_files_only: bool = False):
    from fastembed import TextEmbedding
    return TextEmbedding(model_name=config['name'], cache_dir=_cache_dir(), threads=2,
                         local_files_only=local_files_only)


def _normalize(matrix):
    import numpy as np
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError('Invalid dense embedding matrix')
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if (norms <= 0).any():
        raise ValueError('Zero dense embedding vector')
    return matrix / norms


def build_index(corpus_path: Path, index_dir: Path, dense: bool = True) -> dict:
    """Build JSON lexical indices and optional real normalized .npy dense matrix.

    A dense dependency/download failure yields an explicitly lexical-only manifest.
    Rebuilding is required after any corpus content or encoding configuration change.
    """
    corpus, digest = _load_corpus(corpus_path)
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    folded = os.environ.get('VN_LAW_FOLDED_INDEX', '1') != '0'
    texts = [c.get('embedding_text') or c['original_text'] for c in corpus['chunks']]
    lexical = {'tokens': [tokenize(t) for t in texts],
               'folded_tokens': [tokenize(t, True) for t in texts] if folded else None}
    lexical_bytes = _json_bytes(lexical)
    (index_dir / 'lexical.json').write_bytes(lexical_bytes)
    manifest = {'index_version': INDEX_VERSION, 'release_id': corpus['release_id'],
                'schema_version': corpus['schema_version'], 'corpus_sha256': digest,
                'corpus_content_sha256': _hash(_json_bytes(corpus)),
                'chunk_ids': [c['id'] for c in corpus['chunks']],
                'lexical_config': {**LEXICAL_CONFIG, 'folded': folded},
                'lexical_sha256': _hash(lexical_bytes), 'dense': False, 'model': None,
                'backend': 'lexical-only', 'warnings': []}
    if dense and texts:
        try:
            import numpy as np
            config = _model_config()
            encoder = _encoder(config)
            matrix = _normalize(list(encoder.embed([config['passage_prefix'] + t for t in texts], batch_size=32)))
            if matrix.shape != (len(texts), 384):
                raise ValueError('Embedding shape mismatch: expected one 384-dimensional vector per chunk')
            np.save(index_dir / 'dense.npy', matrix, allow_pickle=False)
            manifest.update(dense=True, model=config, dimension=int(matrix.shape[1]),
                            dense_sha256=_hash((index_dir / 'dense.npy').read_bytes()), backend='hybrid')
            if config['name'] != PREFERRED_MODEL:
                manifest['warnings'].append(f'{PREFERRED_MODEL} unsupported; using supported multilingual {config["name"]} without prefixes.')
            manifest['warnings'].append('Dense model token limits can truncate embedding input; full source parents are retained. Lexical indexing covers all text.')
        except Exception as exc:
            manifest['warnings'].append(f'Dense indexing unavailable; lexical-only: {type(exc).__name__}: {exc}')
    else:
        manifest['warnings'].append('Dense indexing disabled or corpus empty; lexical-only retrieval.')
    if not manifest['dense']:
        (index_dir / 'dense.npy').unlink(missing_ok=True)
    # Manifest written last: interrupted builds cannot validate against prior artifacts.
    (index_dir / 'manifest.json').write_bytes(_json_bytes(manifest))
    return manifest


def _validity(document: dict, parent: dict, when: date, review_queue: list) -> str:
    if document.get('verification_status') != 'verified':
        return 'unknown'
    overrides = document.get('provision_validity') or {}
    # An explicit provision record replaces, rather than inherits, applicability.
    record = overrides.get(parent['id'], document)
    if not isinstance(record, dict):
        return 'unknown'
    if record.get('validity_verified') is not True or not record.get('validity_evidence'):
        return 'unknown'
    if record.get('unresolved_applicability') or record.get('applicability_status') == 'unresolved':
        return 'unknown'
    for item in review_queue:
        if item.get('status') in ('resolved', 'dismissed'):
            continue
        if item.get('document_id') == document['id'] and item.get('parent_id') in (None, parent['id']):
            return 'unknown'
        if item.get('parent_id') == parent['id']:
            return 'unknown'
    try:
        start = date.fromisoformat(record['effective_date'])
        reviewed = date.fromisoformat(record['reviewed_as_of'])
        end = date.fromisoformat(record['expiry_date']) if record.get('expiry_date') else None
        return 'verified' if start <= when <= reviewed and (end is None or when < end) else 'unknown'
    except (KeyError, TypeError, ValueError):
        return 'unknown'


def citation(document: dict, provision: dict) -> str:
    """Render only supplied provenance; explicit unknown markers never guess pages."""
    parts = [str(document.get('title') or document['id'])]
    if document.get('document_number'):
        parts.append(str(document['document_number']))
    for key, label in (('article_number', 'Điều'), ('clause_number', 'khoản'), ('point_number', 'điểm')):
        if provision.get(key) is not None:
            parts.append(f'{label} {provision[key]}')
    start, end = provision.get('start_page'), provision.get('end_page')
    parts.append(f'trang {start}' + (f'–{end}' if end is not None and end != start else '') if start is not None else 'trang chưa xác định')
    parts.append('source=' + str(document.get('source_path') or 'unknown'))
    parts.append('sha256=' + str(document.get('source_hash') or 'unknown'))
    return '[' + '; '.join(parts) + ']'


def _query_details(question: str) -> dict:
    folded = _fold(question)
    def numbers(label):
        return re.findall(r'\b' + label + r'\s+(\d+[a-z]?)(?!\w)', folded)
    doc_numbers = re.findall(r'\b\d{1,4}/\d{4}/[^\W_]+(?:-[^\W_]+)*', question, re.UNICODE)
    intent = 'semantic'
    if numbers('dieu') or numbers('khoan') or doc_numbers:
        intent = 'factoid'
    if any(s in folded for s in ('toan bo', 'nguyen van')):
        intent = 'whole-section'
    if any(s in folded for s in ('ngoai le', 'truong hop ngoai tru')):
        intent = 'exception'
    if any(s in folded for s in ('sua doi', 'bai bo', 'thay the')):
        intent = 'amendment'
    if any(s in folded for s in ('so sanh', 'ket hop')):
        intent = 'analytical'
    dates = re.findall(r'\b\d{4}-\d{2}-\d{2}\b', question)
    if dates:
        intent = 'temporal'
    return {'intent': intent, 'articles': numbers('dieu'), 'clauses': numbers('khoan'),
            'points': re.findall(r'\bđiểm\s+([^\W\d_])\b', question.casefold()),
            'document_numbers': doc_numbers, 'dates': dates}


def publish_index(corpus_path: Path, index_dir: Path, store):
    """Validate offline artifacts then atomically publish through PostgresStore.

    No inferred/reconstructed vectors: every row is tied to the ordered chunk IDs.
    A declared dense index with missing vectors must not become a lexical publish.
    """
    offline = Retriever(corpus_path, index_dir)
    m = offline.manifest
    if m['dense'] and offline.matrix is None:
        raise ValueError('Cannot publish declared dense index: matrix/runtime unavailable')
    vectors = ({cid: offline.matrix[i].tolist() for i, cid in enumerate(m['chunk_ids'])}
               if m['dense'] else None)
    if m['dense'] and m.get('dimension') != 384:
        raise ValueError('PostgreSQL embeddings require 384 dimensions')
    return store.publish(offline.corpus, vectors=vectors,
                         model_name=m['model']['name'] if m['dense'] else None)


class Retriever:
    """Offline artifact/testing retriever. Applications must use PostgresRetriever."""
    def __init__(self, corpus_path: Path, index_dir: Path):
        self.corpus, digest = _load_corpus(corpus_path)
        self.index_dir = Path(index_dir)
        self.manifest = json.loads((self.index_dir / 'manifest.json').read_bytes())
        m = self.manifest
        if (m.get('index_version') != INDEX_VERSION or m.get('release_id') != self.corpus['release_id']
                or m.get('schema_version') != self.corpus['schema_version'] or m.get('corpus_sha256') != digest
                or m.get('chunk_ids') != [c['id'] for c in self.corpus['chunks']]):
            raise ValueError('Index/corpus release or content mismatch; rebuild index')
        if m.get('lexical_config') != {**LEXICAL_CONFIG, 'folded': m.get('lexical_config', {}).get('folded')}:
            raise ValueError('Lexical configuration mismatch; rebuild index')
        raw = (self.index_dir / 'lexical.json').read_bytes()
        if _hash(raw) != m['lexical_sha256']:
            raise ValueError('Lexical artifact checksum mismatch')
        lexical = json.loads(raw)
        if len(lexical['tokens']) != len(self.corpus['chunks']):
            raise ValueError('Lexical row count mismatch')
        self.bm25 = BM25(lexical['tokens'])
        self.folded = BM25(lexical['folded_tokens']) if lexical['folded_tokens'] is not None else None
        self.documents = {d['id']: d for d in self.corpus['documents']}
        self.parents = {p['id']: p for p in self.corpus['parents']}
        self.chunks = self.corpus['chunks']
        self.matrix = None
        self.encoder = None
        self.dense_error = None
        if m['dense']:
            try:
                import numpy as np
                from fastembed import TextEmbedding
            except ImportError as exc:
                self.dense_error = f'Dense runtime missing; lexical-only: {exc}'
            else:
                supported = {x['model']: x for x in TextEmbedding.list_supported_models()}
                config = m['model']
                if config['name'] not in (PREFERRED_MODEL, FALLBACK_MODEL):
                    raise ValueError('Unsupported pinned embedding configuration; rebuild index')
                expected = {'name': config['name'], 'fastembed_version': version('fastembed'),
                            'registry': supported.get(config['name']),
                            'query_prefix': 'query: ' if config['name'] == PREFERRED_MODEL else '',
                            'passage_prefix': 'passage: ' if config['name'] == PREFERRED_MODEL else '',
                            'normalization': 'l2', 'similarity': 'cosine', 'dtype': 'float32'}
                if config != json.loads(_json_bytes(expected)):
                    raise ValueError('Pinned model configuration/runtime mismatch; rebuild index')
                dense_path = self.index_dir / 'dense.npy'
                if not dense_path.exists():
                    self.dense_error = 'Dense matrix missing; lexical-only retrieval.'
                else:
                    if _hash(dense_path.read_bytes()) != m['dense_sha256']:
                        raise ValueError('Dense artifact checksum mismatch')
                    matrix = np.load(dense_path, allow_pickle=False)
                    if matrix.shape != (len(self.chunks), m['dimension']) or not np.isfinite(matrix).all():
                        raise ValueError('Dense matrix shape/content mismatch')
                    if not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-4):
                        raise ValueError('Dense matrix normalization mismatch')
                    self.matrix = matrix

    def _dense_available(self):
        return self.matrix is not None

    def _query_vector(self, question):
        if self.encoder is None:
            self.encoder = _encoder(self.manifest['model'], local_files_only=True)
        config = self.manifest['model']
        vector = _normalize(list(self.encoder.embed([config['query_prefix'] + question])))[0]
        if len(vector) != 384:
            raise ValueError('Query embedding must have 384 dimensions')
        return vector

    def _dense_rank(self, question, allowed, document_id, article_number):
        similarities = self.matrix @ self._query_vector(question)
        return sorted(allowed, key=lambda i: (-float(similarities[i]), i))

    def _related(self, parent, when, mode, warnings):
        related, seen = [], set()
        for rel in self.corpus['relationships']:
            source = rel.get('source_parent_id', rel.get('parent_id'))
            if source != parent['id']:
                continue
            evidence = rel.get('evidence', '')
            article = rel.get('target_article_number', rel.get('target_article'))
            explicit = rel.get('explicit') is True or rel.get('is_explicit') is True
            # Parser records verbatim references without an explicit flag. Accept
            # those only when the exact evidence is present in this source parent
            # and names the recorded target Article (not an inferred graph edge).
            if 'explicit' not in rel and 'is_explicit' not in rel and isinstance(evidence, str):
                explicit = (rel.get('type') == 'references' and evidence in parent['text']
                            and article is not None and re.search(
                                r'\bđiều\s+' + re.escape(str(article)) + r'(?!\w)',
                                evidence, re.IGNORECASE) is not None)
            if not (explicit and rel.get('target_document_number') is None
                    and isinstance(evidence, str) and 'luật này' in unicodedata.normalize('NFC', evidence).casefold()):
                warnings.append(f'Unresolved cross-reference from {parent["id"]}; no safe same-document expansion.')
                continue
            article = rel.get('target_article_number', rel.get('target_article'))
            targets = [p for p in self.parents.values() if p['document_id'] == parent['document_id']
                       and article is not None and _identifier(p.get('article_number')) == _identifier(article)]
            if not targets:
                warnings.append(f'Unresolved cross-reference target from {parent["id"]}.')
            for target in targets:
                if target['id'] in seen or target['id'] == parent['id']:
                    continue
                doc = self.documents[target['document_id']]
                validity = _validity(doc, target, when, self.corpus['review_queue'])
                if mode == 'verified' and validity != 'verified':
                    warnings.append(f'Cross-reference {target["id"]} lacks verified applicability; omitted.')
                    continue
                if len(related) >= 5:
                    warnings.append('Cross-reference context capped at 5 complete parents.')
                    break
                seen.add(target['id'])
                related.append({'parent': target, 'document': doc, 'citation': citation(doc, target),
                                'validity': validity, 'relationship': rel})
        return related

    def _rerank(self, question, ranked, scores, warnings):
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            # Smallest supported multilingual reranker; never substitute an English model.
            models = [m for m in TextCrossEncoder.list_supported_models()
                      if 'multilingual' in m.get('description', '').lower() or 'bge-reranker-v2-m3' in m['model'].lower()]
            if not models:
                raise RuntimeError('No supported multilingual TextCrossEncoder model')
            model = min(models, key=lambda m: m.get('size_in_GB', float('inf')))
            encoder = TextCrossEncoder(model_name=model['model'], cache_dir=_cache_dir(), threads=2, local_files_only=True)
            candidates = ranked[:50]
            values = list(encoder.rerank(question, [self.chunks[i]['original_text'] for i in candidates]))
            if len(values) != len(candidates) or not all(math.isfinite(float(v)) for v in values):
                raise ValueError('Invalid reranker score count/content')
            new_scores = dict(zip(candidates, map(float, values)))
            return sorted(candidates, key=lambda i: (-new_scores[i], i)), new_scores
        except Exception as exc:
            warnings.append(f'Reranking unavailable; retained RRF ranking: {type(exc).__name__}: {exc}')
            return ranked, scores

    def search(self, question: str, top_k: int = 5, as_of_date: str | None = None,
               document_id: str | None = None, article_number: str | None = None,
               mode: str = 'research', rerank: bool = False) -> dict:
        started = time.perf_counter()
        if mode not in ('research', 'verified'):
            raise ValueError('mode must be research or verified')
        if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= 50:
            raise ValueError('top_k must be an integer between 1 and 50 complete parents')
        if not isinstance(question, str) or not question.strip():
            raise ValueError('question must be nonempty text')
        details = _query_details(question)
        if len(set(details['dates'])) > 1 and as_of_date is None:
            raise ValueError('Multiple dates detected; supply a single as_of_date')
        when = date.fromisoformat(as_of_date or (details['dates'][0] if details['dates'] else date.today().isoformat()))
        warnings = list(self.manifest['warnings'])
        if mode == 'research':
            warnings.append('Research text discovery only: applicability is unknown unless separately verified for the requested date; not legal advice.')
        if self.dense_error:
            warnings.append(self.dense_error)
        articles = {_identifier(a) for a in details['articles']}
        clauses = {_identifier(a) for a in details['clauses']}
        points = {_identifier(a) for a in details['points']}
        numbers = {_identifier(n) for n in details['document_numbers']}
        allowed, validity = set(), {}
        for i, chunk in enumerate(self.chunks):
            parent = self.parents[chunk['parent_id']]
            doc = self.documents[chunk['document_id']]
            if document_id is not None and doc['id'] != document_id:
                continue
            article = _identifier(chunk.get('article_number', parent.get('article_number')))
            if article_number is not None and article != _identifier(article_number):
                continue
            if articles and article not in articles:
                continue
            if clauses and _identifier(chunk.get('clause_number')) not in clauses:
                continue
            if points and _identifier(chunk.get('point_number')) not in points:
                continue
            if numbers and _identifier(doc.get('document_number')) not in numbers:
                continue
            state = _validity(doc, parent, when, self.corpus['review_queue'])
            if mode == 'verified' and state != 'verified':
                continue
            validity[i] = state
            allowed.add(i)
        rankings = [self.bm25.rank(tokenize(question), allowed)]
        if self.folded:
            rankings.append(self.folded.rank(tokenize(question, True), allowed))
        # Identifier-only queries still retrieve exact metadata matches even when
        # identifiers are not repeated inside the source/embedding text.
        if articles or clauses or points or numbers or article_number is not None or document_id is not None:
            rankings.append(sorted(allowed))
        backend = 'lexical-only'
        if self._dense_available() and allowed:
            try:
                rankings.append(self._dense_rank(question, allowed, document_id, article_number))
                backend = 'hybrid'
            except Exception as exc:
                warnings.append(f'Dense query unavailable; lexical-only: {type(exc).__name__}: {exc}')
        scores = defaultdict(float)
        for ranking in rankings:
            for rank, i in enumerate(ranking, 1):
                scores[i] += 1 / (LEXICAL_CONFIG['rrf_k'] + rank)
        ranked = sorted(scores, key=lambda i: (-scores[i], i))
        if rerank and ranked:
            ranked, scores = self._rerank(question, ranked, scores, warnings)
        hits, seen = [], set()
        for i in ranked:
            chunk = self.chunks[i]
            parent = self.parents[chunk['parent_id']]
            if parent['id'] in seen:
                continue
            seen.add(parent['id'])
            doc = self.documents[chunk['document_id']]
            hits.append({'chunk': chunk, 'parent': parent, 'document': doc, 'score': float(scores[i]),
                         'citation': citation(doc, chunk), 'validity': validity[i],
                         'related': self._related(parent, when, mode, warnings)})
            if len(hits) >= top_k:
                break
        if mode == 'verified' and not hits:
            warnings.append('No matching evidence with verified source and date-bounded applicability; abstain from legal conclusions.')
        return {'release_id': self.corpus['release_id'], 'intent': 'temporal' if as_of_date else details['intent'],
                'query': question, 'as_of_date': when.isoformat(), 'mode': mode, 'backend': backend,
                'warnings': list(dict.fromkeys(warnings)), 'hits': hits,
                'latency_ms': round((time.perf_counter() - started) * 1000, 3)}


class PostgresRetriever(Retriever):
    """Pinned database corpus + exact BM25, with pgvector-only dense ranking.

    index_dir optionally supplies model/release metadata, never lexical or vector
    data. Without it, dense inference requires model_name in database status.
    No database failure falls back to a local corpus or local dense matrix.
    """
    def __init__(self, store, index_dir: Path | None = None):
        self.store = store
        self.index_dir = Path(index_dir) if index_dir is not None else None
        manifest = (json.loads((self.index_dir / 'manifest.json').read_bytes())
                    if self.index_dir is not None else None)
        self.corpus = store.load_corpus(release_id=manifest['release_id'] if manifest else None)
        _validate_corpus(self.corpus)
        self.documents = {d['id']: d for d in self.corpus['documents']}
        self.parents = {p['id']: p for p in self.corpus['parents']}
        self.chunks = self.corpus['chunks']
        self.chunk_positions = {c['id']: i for i, c in enumerate(self.chunks)}
        self.matrix = None  # Never load or rank a .npy file in this backend.
        self.encoder = None
        self.dense_error = None
        if manifest:
            if (manifest.get('index_version') != INDEX_VERSION
                    or manifest.get('release_id') != self.corpus['release_id']
                    or manifest.get('schema_version') != self.corpus['schema_version']
                    or manifest.get('chunk_ids') != [c['id'] for c in self.chunks]
                    or manifest.get('corpus_content_sha256') != _hash(_json_bytes(self.corpus))):
                raise ValueError('Database corpus/index content mismatch; republish index')
            if manifest.get('lexical_config') != {**LEXICAL_CONFIG, 'folded': manifest.get('lexical_config', {}).get('folded')}:
                raise ValueError('Lexical configuration mismatch')
            self.manifest = manifest
        else:
            status = store.status()
            # Only trust metadata explicitly bound to the loaded immutable release.
            model_name = (status.get('model_name')
                          if status.get('release_id') == self.corpus['release_id'] else None)
            self.manifest = {'release_id': self.corpus['release_id'], 'warnings': [],
                             'dense': False, 'model': None,
                             'lexical_config': {**LEXICAL_CONFIG, 'folded': True}}
            if model_name:
                try:
                    config = _model_config()
                    if config['name'] != model_name:
                        raise ValueError('Published model differs from supported runtime model')
                    self.manifest.update(model=config, dense=True, dimension=384)
                    if model_name != PREFERRED_MODEL:
                        self.manifest['warnings'].append(
                            f'{PREFERRED_MODEL} unsupported; published supported multilingual {model_name} (384 dimensions).')
                except Exception as exc:
                    self.dense_error = f'Dense model metadata unavailable; lexical-only: {exc}'
            else:
                self.manifest['warnings'].append('No release-pinned dense model metadata; lexical-only retrieval.')
        if self.manifest['dense']:
            try:
                expected = json.loads(_json_bytes(_model_config()))
                if self.manifest.get('dimension') != 384 or self.manifest['model'] != expected:
                    raise ValueError('Pinned model configuration/runtime mismatch; rebuild index')
            except ImportError as exc:
                self.dense_error = f'Dense runtime missing; lexical-only: {exc}'
        texts = [c.get('embedding_text') or c['original_text'] for c in self.chunks]
        self.bm25 = BM25([tokenize(t) for t in texts])
        self.folded = (BM25([tokenize(t, True) for t in texts])
                       if self.manifest['lexical_config']['folded'] else None)

    def _dense_available(self):
        return self.manifest['dense'] and self.dense_error is None

    def _dense_rank(self, question, allowed, document_id, article_number):
        # Request the pinned corpus count so post-SQL applicability/clause filters
        # cannot lose eligible candidates behind an arbitrary top-50 cutoff.
        rows = self.store.dense_search(
            self._query_vector(question).tolist(), self.corpus['release_id'],
            limit=max(50, len(self.chunks)), document_id=document_id,
            article_number=article_number)
        scores = {}
        for chunk_id, score in rows:
            if chunk_id not in self.chunk_positions or not math.isfinite(float(score)):
                raise ValueError('Invalid pgvector candidate for pinned release')
            i = self.chunk_positions[chunk_id]
            if i in allowed:
                scores[i] = float(score)
        return sorted(scores, key=lambda i: (-scores[i], i))

