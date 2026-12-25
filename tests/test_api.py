"""HTTP integration tests: synthetic fixtures are not legal-quality evaluation.

The final smoke test uses the actual PostgreSQL-backed service, read-only; it
skips if no initialized corpus exists. UI execution uses a labelled synthetic
DOM/fetch harness, not a claim of cross-browser or screen-reader validation.
"""
import json
from pathlib import Path
import shutil
import subprocess

import pytest
from fastapi.testclient import TestClient
from psycopg import OperationalError

from vn_law import api


@pytest.fixture
def synthetic(monkeypatch, tmp_path):
    monkeypatch.delenv('VN_LAW_API_TOKEN', raising=False)
    pdf = tmp_path / 'synthetic.pdf'
    pdf.write_bytes(b'%PDF-1.4\n% SYNTHETIC TEST FILE, not a legal document\n%%EOF')

    class SyntheticService:
        calls = []
        failure = None
        corpus = {'release_id': 'SYNTHETIC-TEST-ONLY', 'documents': [
            {'id': 'synthetic', 'title': '<script>untrusted source</script>',
             'source_path': str(pdf), 'source_hash': 'synthetic-fixture'}],
             'review_queue': [{'reason': 'SYNTHETIC: unverified OCR'}]}

        def __init__(self, output):
            pass

        def sources(self):
            return self.corpus['documents']

        def ask(self, question, scope):
            if self.failure:
                raise self.failure
            self.calls.append((question, scope))
            text = '<img src=x onerror=alert(1)> SYNTHETIC excerpt'
            return {'result': {'answer': text, 'claims': [], 'limitations': ['SYNTHETIC uncertainty'],
                              'status': 'answered', 'generation_mode': 'offline'},
                    'evidence': {'hits': [{'citation': 'SYNTHETIC citation',
                                          'chunk': {'id': 'c1', 'original_text': text},
                                          'parent': {'id': 'p1', 'text': text + ' FULL PARENT'},
                                          'document': self.corpus['documents'][0], 'validity': 'unknown'}]}}

    monkeypatch.setattr(api, 'Service', SyntheticService)
    with TestClient(api.create_app(tmp_path)) as client:
        yield client, SyntheticService


def test_synthetic_static_and_security_headers(synthetic):
    client, _ = synthetic
    for url in ['/', '/static/app.js', '/static/style.css', '/health/live']:
        response = client.get(url)
        assert response.status_code == 200
        assert response.headers['cache-control'] == 'no-store'
        assert response.headers['x-content-type-options'] == 'nosniff'
        assert "frame-ancestors 'none'" in response.headers['content-security-policy']
    assert 'id="question"' in client.get('/').text
    assert client.get('/openapi.json').status_code == 404
    assert client.get('/static/../service.py').status_code == 404


def test_synthetic_sources_review_pdf_and_question(synthetic):
    client, service = synthetic
    assert client.get('/health/ready').json()['legal_accuracy'] == 'unvalidated'
    sources = client.get('/v1/sources').json()['sources']
    assert sources[0]['id'] == 'synthetic'
    assert 'source_path' not in sources[0]
    assert client.get('/v1/review-queue').json()['items']
    pdf = client.get('/v1/sources/synthetic/pdf')
    assert pdf.status_code == 200 and pdf.content.startswith(b'%PDF-1.4')
    assert pdf.headers['content-type'] == 'application/pdf'
    assert client.get('/v1/sources/unknown/pdf').status_code == 404
    response = client.post('/v1/questions', json={'question': 'Synthetic question', 'as_of_date': '2026-01-01',
                                                 'document_id': 'synthetic', 'article_number': '5', 'mode': 'research'})
    assert response.status_code == 200
    assert response.json()['result']['generation_mode'] == 'offline'
    assert '<img' in response.json()['result']['answer']  # data, never interpreted as markup by UI
    assert 'source_path' not in response.text
    question, scope = service.calls[-1]
    assert question.generate is False and question.top_k == 5
    assert question.as_of_date.isoformat() == '2026-01-01'
    assert scope == 'local-operator'
    service.corpus['documents'][0]['source_path'] = 'missing.pdf'
    assert client.get('/v1/sources/synthetic/pdf').status_code == 404


@pytest.mark.parametrize('route', ['/health/ready', '/v1/sources', '/v1/review-queue', '/v1/sources/synthetic/pdf', '/v1/questions'])
def test_synthetic_auth_all_corpus_routes(synthetic, monkeypatch, route):
    client, service = synthetic
    monkeypatch.setenv('VN_LAW_API_TOKEN', 'synthetic-test-secret')
    def call(headers):
        if route == '/v1/questions':
            return client.post(route, json={'question': 'Synthetic question'}, headers=headers)
        return client.get(route, headers=headers)
    for headers in [{}, {'Authorization': 'Bearer incorrect'}]:
        response = call(headers)
        assert response.status_code == 401
        assert response.headers['www-authenticate'] == 'Bearer'
        assert 'synthetic-test-secret' not in response.text
    assert call({'Authorization': 'Bearer synthetic-test-secret'}).status_code == 200
    assert client.get('/health/live').status_code == 200


@pytest.mark.parametrize('payload', [
    {}, {'question': 'x'}, {'question': ' ' * 5}, {'question': 'x' * 4001},
    {'question': 'valid', 'top_k': 0}, {'question': 'valid', 'top_k': 11},
    {'question': 'valid', 'as_of_date': '2026-02-30'},
    {'question': 'valid', 'article_number': '../secret'},
    {'question': 'valid', 'document_id': 'x' * 151},
    {'question': 'valid', 'mode': 'unknown'},
    {'question': 'valid', 'secret': 'do-not-echo'},
])
def test_synthetic_question_validation(synthetic, payload):
    client, service = synthetic
    response = client.post('/v1/questions', json=payload)
    assert response.status_code == 422
    assert 'do-not-echo' not in response.text
    assert not service.calls


@pytest.mark.parametrize('content,headers,expected', [
    (b'x' * 20001, {}, 413),
    (b'{}', {'content-length': '-1'}, 400),
    (b'{}', {'content-length': 'bad'}, 400),
    (b'{}', {'content-length': '1'}, 400),
    (b'x' * 20001, {'content-length': '1'}, 413),
    (b'{"secret":', {}, 422),
])
def test_synthetic_body_bounds(synthetic, content, headers, expected):
    client, _ = synthetic
    response = client.post('/v1/questions', content=content, headers=headers)
    assert response.status_code == expected
    assert response.headers['cache-control'] == 'no-store'
    assert 'secret' not in response.text


def test_synthetic_stream_requires_length(synthetic):
    client, _ = synthetic
    response = client.post('/v1/questions', content=iter([b'{}']))
    assert response.status_code == 411


@pytest.mark.parametrize('failure,code', [
    (ValueError('password=DO-NOT-LEAK'), 400),
    (RuntimeError('password=DO-NOT-LEAK'), 503),
    (OperationalError('postgresql://user:DO-NOT-LEAK@host/db'), 503),
    (OSError('private/path/DO-NOT-LEAK'), 503),
    (TypeError('DO-NOT-LEAK'), 500),
])
def test_synthetic_error_redaction(synthetic, failure, code):
    client, service = synthetic
    service.failure = failure
    response = client.post('/v1/questions', json={'question': 'Synthetic question'})
    assert response.status_code == code
    assert 'DO-NOT-LEAK' not in response.text


def test_synthetic_database_startup_retry(monkeypatch, tmp_path):
    monkeypatch.delenv('VN_LAW_API_TOKEN', raising=False)
    attempts = []
    def unavailable(output):
        attempts.append(output)
        raise OperationalError('password=DO-NOT-LEAK')
    monkeypatch.setattr(api, 'Service', unavailable)
    with TestClient(api.create_app(tmp_path)) as client:
        for _ in range(2):
            response = client.get('/health/ready')
            assert response.status_code == 503
            assert 'DO-NOT-LEAK' not in response.text
        assert len(attempts) == 2
        assert client.get('/health/live').status_code == 200


def test_synthetic_rate_limit(synthetic, monkeypatch):
    client, _ = synthetic
    monkeypatch.setattr(api.TokenBucket, 'take', lambda self: False)
    response = client.post('/v1/questions', json={'question': 'Synthetic question'})
    assert response.status_code == 429
    assert response.headers['retry-after'] == '2'


def test_synthetic_bucket_bounds():
    bucket = api.TokenBucket(capacity=2, refill_per_second=0)
    assert bucket.take() and bucket.take()
    assert not bucket.take()


def test_real_postgres_service_read_only_smoke(tmp_path, monkeypatch):
    """No fabricated corpus or embedding. A missing real corpus is a skip."""
    monkeypatch.delenv('VN_LAW_API_TOKEN', raising=False)
    with TestClient(api.create_app(tmp_path)) as client:
        ready = client.get('/health/ready')
        if ready.status_code == 503:
            pytest.skip('Actual PostgreSQL service has no available initialized corpus')
        assert ready.status_code == 200
        assert client.get('/v1/sources').status_code == 200
        response = client.post('/v1/questions', json={'question': 'Điều 5', 'generate': False, 'top_k': 1})
        assert response.status_code == 200
        assert response.json()['result']['generation_mode'] == 'offline'
        assert 'source_path' not in response.text


def test_synthetic_dom_executes_actual_ui():
    """Run shipped JS with explicit fake DOM/fetch; no invented browser result."""
    node = shutil.which('node')
    if not node:
        pytest.skip('Node is required for synthetic DOM execution')
    script = Path(api.__file__).parent / 'static' / 'app.js'
    harness = r'''
const fs = require('fs');
const vm = require('vm');
const assert = require('assert/strict');
class Element {
  constructor(tag) { this.tagName=tag; this.children=[]; this.value=''; this.events={}; this.attrs={}; this.textContent=''; }
  append(...items) { this.children.push(...items); }
  replaceChildren(...items) { this.children=items; }
  setAttribute(k,v) { this.attrs[k]=v; }
  addEventListener(k,fn) { this.events[k]=fn; }
  before(item) { this.beforeItem=item; }
  reportValidity() { return true; }
  click() { this.clicked=true; }
  remove() { this.removed=true; }
  set innerHTML(value) { throw Error('Unsafe HTML insertion'); }
}
const ids={};
for (const id of ['query','question','date','mode','document','article','token','reload','submit','status','answer','evidence','coverage']) ids[id]=new Element(id);
ids.coverage.parentElement=new Element('details');
ids.mode.value='research';
ids.token.value='synthetic-token';
const document={getElementById:id=>ids[id],createElement:tag=>new Element(tag),body:new Element('body')};
const attack='<img src=x onerror=alert(1)>';
const calls=[];
let fail=false;
const payload={result:{answer:attack,limitations:['uncertain'],status:'answered',as_of_date:'2026-01-01'},
 evidence:{hits:[{citation:'SYNTHETIC citation',chunk:{original_text:attack},parent:{text:'FULL PARENT '+attack},document:{id:'test/id',title:attack},validity:'unknown'}]}};
async function fetch(path,opts) {
 calls.push({path,opts});
 if(fail) return {ok:false,status:503};
 let data=path==='/v1/sources'?{sources:[{id:'test/id',title:attack}]}:path==='/v1/review-queue'?{items:[]}:payload;
 return {ok:true,json:async()=>data,blob:async()=>new Blob(['%PDF-SYNTHETIC'])};
}
const urls=[];
const context={document,fetch,Headers,AbortController,Blob,Set,Error,TypeError,JSON,encodeURIComponent,
 URL:{createObjectURL:b=>{urls.push(b);return 'blob:synthetic';},revokeObjectURL:()=>{}},
 setTimeout:()=>1,clearTimeout:()=>{}};
vm.runInNewContext(fs.readFileSync(process.argv[1],'utf8'),context);
const tick=()=>new Promise(resolve=>setImmediate(resolve));
const flatten=e=>[e,...e.children.flatMap(flatten)];
(async()=>{
 await tick();
 assert.equal(ids.document.children.length,2);
 assert.equal(ids.document.children[1].textContent,attack);
 const sources=ids.coverage.parentElement.beforeItem;
 assert(flatten(sources).some(e=>e.textContent===attack));
 ids.question.value='Synthetic question'; ids.date.value='2026-01-01'; ids.document.value='test/id'; ids.article.value='5';
 await ids.query.events.submit({preventDefault(){}});
 const post=calls.find(c=>c.path==='/v1/questions');
 const body=JSON.parse(post.opts.body);
 assert.equal(post.opts.method,'POST'); assert.equal(body.generate,false); assert.equal(body.article_number,'5');
 assert.equal(body.document_id,'test/id'); assert.equal(post.opts.headers.get('Authorization'),'Bearer synthetic-token');
 assert(flatten(ids.answer).some(e=>e.textContent===attack));
 assert(flatten(ids.evidence).some(e=>e.textContent==='FULL PARENT '+attack));
 assert(flatten(ids.evidence).some(e=>e.tagName==='summary'));
 const pdf=flatten(ids.evidence).find(e=>e.tagName==='button');
 await pdf.events.click();
 assert(calls.some(c=>c.path==='/v1/sources/test%2Fid/pdf' && c.opts.headers.get('Authorization')==='Bearer synthetic-token'));
 assert.equal(urls.length,1); assert.equal(document.body.children[0].href,'blob:synthetic');
 fail=true; await ids.query.events.submit({preventDefault(){}});
 assert.equal(ids.submit.disabled,false); assert.equal(ids.answer.children.length,0);
 assert(ids.status.textContent.includes('chưa sẵn sàng'));
 assert.equal(ids.answer.attrs['aria-busy'],'false');
 console.log('Synthetic DOM: source loading, safe text, submit, parent expansion, authenticated PDF blob, failure recovery passed');
})().catch(e=>{console.error(e);process.exitCode=1;});
'''
    result = subprocess.run([node, '-e', harness, str(script)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'passed' in result.stdout
