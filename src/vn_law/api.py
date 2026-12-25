"""Bounded local HTTP interface; optional bearer auth protects corpus routes."""
from __future__ import annotations
import hmac
import os
import threading
import time
from pathlib import Path
from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from psycopg import Error as DatabaseError
from .service import Question, Service


class TokenBucket:
    def __init__(self, capacity=20, refill_per_second=0.5):
        self.capacity, self.refill = capacity, refill_per_second
        self.tokens, self.last = float(capacity), time.monotonic()
        self.lock = threading.Lock()

    def take(self):
        with self.lock:
            now = time.monotonic()
            self.tokens = min(self.capacity, self.tokens + (now-self.last)*self.refill)
            self.last = now
            if self.tokens < 1:
                return False
            self.tokens -= 1
            return True


def public_data(value):
    """Do not publish server-local source paths in evidence or metadata."""
    if isinstance(value, dict):
        return {k: public_data(v) for k, v in value.items() if k != 'source_path'}
    if isinstance(value, list):
        return [public_data(v) for v in value]
    return value


def create_app(output_dir: Path | None = None) -> FastAPI:
    app = FastAPI(title='Vietnamese Law Assistant', version='0.2.0',
                  docs_url=None, redoc_url=None, openapi_url=None)
    output = Path(output_dir or os.getenv('VN_LAW_OUTPUT', 'output')).resolve()
    state = {'service': None}
    init_lock = threading.Lock()
    limiter = TokenBucket()
    static = Path(__file__).parent / 'static'
    if static.exists():
        app.mount('/static', StaticFiles(directory=static), name='static')

    @app.middleware('http')
    async def bounds(request: Request, call_next):
        response = None
        length = request.headers.get('content-length')
        if length is not None:
            if not length.isascii() or not length.isdigit():
                response = JSONResponse({'detail': 'Invalid content length'}, status_code=400)
            elif int(length) > 20000:
                response = JSONResponse({'detail': 'Request too large'}, status_code=413)
        if response is None and request.method == 'POST':
            if length is None:
                response = JSONResponse({'detail': 'Content-Length required'}, status_code=411)
            else:
                body = bytearray()
                async for chunk in request.stream():
                    if len(body) + len(chunk) > 20000:
                        response = JSONResponse({'detail': 'Request too large'}, status_code=413)
                        break
                    body.extend(chunk)
                if response is None:
                    if len(body) != int(length):
                        response = JSONResponse({'detail': 'Content length mismatch'}, status_code=400)
                    else:
                        request._body = bytes(body)
        if response is None:
            try:
                response = await call_next(request)
            except Exception:
                # Never reflect database DSNs, provider responses, paths or tokens.
                response = JSONResponse({'detail': 'Internal processing error'}, status_code=500)
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Cache-Control'] = 'no-store'
        response.headers['Content-Security-Policy'] = "default-src 'self'; style-src 'self'; script-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'self'"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        # FastAPI's default error includes caller input; never echo it back.
        return JSONResponse({'detail': 'Invalid request fields'}, status_code=422)

    @app.exception_handler(DatabaseError)
    async def database_unavailable(request, exc):
        return JSONResponse({'detail': 'Database unavailable; no legal conclusion was generated.'}, status_code=503)

    def auth(request: Request):
        secret = os.getenv('VN_LAW_API_TOKEN')
        supplied = request.headers.get('authorization', '').encode('utf-8')
        if secret and not hmac.compare_digest(supplied, ('Bearer '+secret).encode('utf-8')):
            raise HTTPException(401, 'Invalid bearer credential', headers={'WWW-Authenticate': 'Bearer'})
        return 'authenticated-operator' if secret else 'local-operator'

    def get_service():
        if state['service'] is None:
            with init_lock:
                if state['service'] is None:
                    try:
                        state['service'] = Service(output)
                    except (OSError, ValueError, RuntimeError, DatabaseError):
                        raise HTTPException(503, 'Database/corpus unavailable. Initialize and publish a corpus release.') from None
        return state['service']

    @app.get('/')
    def home():
        return FileResponse(static / 'index.html')

    @app.get('/health/live')
    def live():
        return {'status': 'ok'}

    @app.get('/health/ready')
    def ready(scope=Depends(auth)):
        service = get_service()
        return {'status': 'ready', 'release_id': service.corpus['release_id'],
                'legal_accuracy': 'unvalidated', 'documents': len(service.corpus['documents'])}

    @app.get('/v1/sources')
    def sources(scope=Depends(auth)):
        return {'sources': public_data(get_service().sources())}

    @app.get('/v1/review-queue')
    def review(scope=Depends(auth)):
        return {'items': public_data(get_service().corpus.get('review_queue', []))}

    @app.get('/v1/sources/{document_id}/pdf')
    def source(document_id: str, scope=Depends(auth)):
        service = get_service()
        doc = next((d for d in service.corpus['documents'] if d['id'] == document_id), None)
        if not doc:
            raise HTTPException(404, 'Unknown document')
        path = Path(doc.get('source_path', '')).resolve()
        if not path.is_file() or path.suffix.lower() != '.pdf':
            raise HTTPException(404, 'Original unavailable')
        return FileResponse(path, media_type='application/pdf', filename=path.name)

    @app.post('/v1/questions')
    def ask(question: Question, scope=Depends(auth)):
        if not question.question.strip():
            raise HTTPException(422, 'A nonempty question is required')
        if not limiter.take():
            raise HTTPException(429, 'Rate limit exceeded', headers={'Retry-After': '2'})
        try:
            return public_data(get_service().ask(question, scope))
        except ValueError:
            raise HTTPException(400, 'Request cannot be processed with the current configuration.') from None
        except (RuntimeError, OSError):
            raise HTTPException(503, 'Processing unavailable; no legal conclusion was generated.') from None

    return app
