"""Shared application service: immutable releases, bounded cache, private telemetry."""
from __future__ import annotations
import json
import math
import os
import threading
import time
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = '1'


class Question(BaseModel):
    model_config = ConfigDict(extra='forbid')
    question: str = Field(min_length=2, max_length=4000)
    as_of_date: date | None = None
    document_id: str | None = Field(default=None, max_length=150)
    article_number: str | None = Field(default=None, pattern=r'^\d+[a-zđ]?$')
    mode: str = Field(default='research', pattern='^(research|verified)$')
    top_k: int = Field(default=5, ge=1, le=10)
    generate: bool = False
    rerank: bool = False


class MemoryCache:
    def __init__(self, ttl=3600, limit=256):
        if ttl <= 0 or limit < 1:
            raise ValueError('Cache TTL and capacity must be positive')
        self.ttl, self.limit = ttl, limit
        self.items = {}
        self.lock = threading.Lock()

    @staticmethod
    def key(payload):
        import hashlib
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                         separators=(',', ':')).encode()).hexdigest()

    def get(self, key):
        with self.lock:
            item = self.items.get(key)
            if item is None:
                return None
            if time.monotonic() - item[0] >= self.ttl:
                del self.items[key]
                return None
            return json.loads(item[1])

    def set(self, key, value):
        encoded = json.dumps(value, ensure_ascii=False)
        with self.lock:
            now = time.monotonic()
            for expired in [k for k, v in self.items.items() if now - v[0] >= self.ttl]:
                del self.items[expired]
            if key not in self.items and len(self.items) >= self.limit:
                del self.items[next(iter(self.items))]
            self.items[key] = (now, encoded)


class Service:
    def __init__(self, output_dir: Path):
        from .retrieval import PostgresRetriever
        from .storage import PostgresStore
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.store = PostgresStore()
        self.retriever = PostgresRetriever(self.store)
        # The retriever owns the one immutable DB snapshot. Never load it again.
        self.corpus = self.retriever.corpus
        self._index_identity = MemoryCache.key(self.retriever.manifest)
        self.cache = MemoryCache()
        self._snapshot_lock = threading.Lock()
        self.lock = threading.Lock()  # Serializes mutable inference sessions only.
        self._event_lock = threading.Lock()
        self.max_concurrency = threading.BoundedSemaphore(2)

    def _snapshot(self):
        from .retrieval import PostgresRetriever
        with self._snapshot_lock:
            status = self.store.status()
            active = status.get('active_release_id', status.get('release_id'))
            if not active:
                raise RuntimeError('No active corpus release')
            if active != self.corpus['release_id']:
                # Construct fully before publishing; failures leave the old snapshot
                # intact, but this request fails rather than serving stale evidence.
                retriever = PostgresRetriever(self.store)
                identity = MemoryCache.key(retriever.manifest)
                self.retriever = retriever
                self.corpus = retriever.corpus
                self._index_identity = identity
            return self.retriever, self.corpus, self._index_identity

    def ask(self, request: Question, scope: str = 'local') -> dict:
        from . import answering
        from .retrieval import _query_details
        if request.generate and os.getenv('VN_LAW_ALLOW_REMOTE') != '1':
            raise ValueError('Remote generation is disabled. Configure explicit opt-in first.')
        payload = request.model_dump(mode='json')
        # Mirror the retriever's date resolution for lookup only. Passing a default
        # as_of_date into search would incorrectly turn every intent into temporal.
        dates = _query_details(request.question)['dates']
        if request.as_of_date is None and len(set(dates)) > 1:
            raise ValueError('Multiple dates detected; supply a single as_of_date')
        effective_date = date.fromisoformat(payload['as_of_date'] or
                                           (dates[0] if dates else date.today().isoformat())).isoformat()
        trace_id = uuid.uuid4().hex
        start = time.perf_counter()
        release_id = None
        acquired = False
        try:
            if not self.max_concurrency.acquire(blocking=False):
                raise RuntimeError('Service busy; retry shortly.')
            acquired = True
            retriever, corpus, index_identity = self._snapshot()
            release_id = corpus['release_id']
            identity = {'request': payload, 'effective_date': effective_date, 'scope': scope,
                        'release': release_id, 'index': index_identity,
                        'prompt_version': answering.PROMPT_VERSION, 'schema_version': SCHEMA_VERSION,
                        'model': os.getenv('VN_LAW_LLM_MODEL'),
                        'provider': os.getenv('VN_LAW_LLM_BASE_URL')}
            key = self.cache.key(identity)
            cached = self.cache.get(key)
            if cached is not None:
                cached['cache_hit'] = True
                cached['trace_id'] = trace_id
                cached['elapsed_ms'] = round((time.perf_counter()-start)*1000, 2)
                self._event(trace_id, 'cache_hit', time.perf_counter()-start, cached, release_id)
                return cached
            with self.lock:
                evidence = retriever.search(**{k: v for k, v in payload.items() if k != 'generate'})
            # If midnight passed while waiting for inference, cache under the date
            # actually used by retrieval, not the earlier lookup date.
            identity['effective_date'] = evidence['as_of_date']
            key = self.cache.key(identity)
            result = answering.answer(payload['question'], evidence, generate=request.generate)
            response = {'result': result, 'evidence': evidence, 'cache_hit': False,
                        'trace_id': trace_id, 'elapsed_ms': round((time.perf_counter()-start)*1000, 2)}
            status = str(result.get('status', '')).lower()
            if not any(x in status for x in ('error', 'failure', 'unavailable')):
                self.cache.set(key, response)
            self._event(trace_id, 'completed', time.perf_counter()-start, response, release_id)
            return response
        except Exception:
            self._event(trace_id, 'failed', time.perf_counter()-start, {}, release_id)
            raise
        finally:
            if acquired:
                self.max_concurrency.release()

    def _event(self, trace_id: str, status: str, elapsed: float, response: dict,
               release_id: str | None = None) -> None:
        # Telemetry is best effort, never an alternate failure path. Allowlist
        # numeric usage fields rather than logging arbitrary provider payloads.
        try:
            raw_usage = response.get('result', {}).get('usage') or {}
            usage = {k: v for k, v in raw_usage.items()
                     if k in ('prompt_tokens', 'completion_tokens', 'total_tokens', 'cost',
                              'attempts', 'generation_latency_ms')
                     and (v is None or (type(v) in (int, float) and math.isfinite(v)))}
            record = {'timestamp': datetime.now(timezone.utc).isoformat(), 'trace_id': trace_id,
                      'status': status, 'release_id': release_id,
                      'elapsed_ms': round(elapsed*1000, 2),
                      'evidence_ids': [h['chunk']['id'] for h in response.get('evidence', {}).get('hits', [])],
                      'usage': usage}
            # Deliberately omit query, answer, principal, credentials and exceptions.
            with self._event_lock:
                with (self.output_dir / 'events.jsonl').open('a', encoding='utf-8') as f:
                    f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
        except Exception:
            pass

    def sources(self) -> list[dict]:
        _, corpus, _ = self._snapshot()
        return [{k: v for k, v in d.items() if k != 'source_path'} for d in corpus['documents']]
