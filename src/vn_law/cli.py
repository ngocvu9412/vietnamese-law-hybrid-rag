"""CLI for ingestion, PostgreSQL publication, research and evaluation."""
import argparse
import json
import os
from pathlib import Path
from dotenv import load_dotenv


def main():
    load_dotenv(Path.cwd() / '.env')
    parser = argparse.ArgumentParser(description='Vietnamese Law Assistant — unvalidated research prototype')
    parser.add_argument('--output', type=Path, default=Path('output'))
    sub = parser.add_subparsers(dest='command', required=True)
    ing = sub.add_parser('ingest'); ing.add_argument('--data', type=Path, default=Path('data')); ing.add_argument('--ocr', action='store_true')
    sub.add_parser('enrich')
    sub.add_parser('db-init')
    sub.add_parser('status')
    index = sub.add_parser('index'); index.add_argument('--lexical-only', action='store_true')
    sub.add_parser('publish')
    ask = sub.add_parser('ask'); ask.add_argument('question'); ask.add_argument('--date'); ask.add_argument('--document'); ask.add_argument('--article'); ask.add_argument('--verified', action='store_true'); ask.add_argument('--generate',action='store_true'); ask.add_argument('--top-k',type=int,default=5)
    serve = sub.add_parser('serve'); serve.add_argument('--port',type=int,default=8000)
    smoke = sub.add_parser('smoke-dataset'); smoke.add_argument('--destination',type=Path,default=Path('evals/candidate_smoke.jsonl'))
    ev = sub.add_parser('evaluate'); ev.add_argument('dataset',type=Path); ev.add_argument('--report',type=Path,default=Path('output/evaluation.json'))
    args = parser.parse_args()
    out = args.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    if args.command=='ingest':
        from .ingestion import ingest
        corpus=ingest(args.data,out,ocr=args.ocr)
        result={k:len(corpus[k]) for k in ['documents','parents','chunks','review_queue']}
        result['release_id']=corpus['release_id']
    elif args.command=='enrich':
        from .metadata import enrich
        result=enrich(out/'corpus.json')
    elif args.command in ('db-init','status','publish','smoke-dataset'):
        from .storage import PostgresStore
        store=PostgresStore()
        if args.command=='db-init': store.init_schema(); result=store.status()
        elif args.command=='status': result=store.status()
        elif args.command=='publish':
            from .retrieval import publish_index
            store.init_schema(); result=publish_index(out/'corpus.json',out/'index',store)
        else:
            from .evaluation import make_smoke_dataset
            result=make_smoke_dataset(store.load_corpus(),args.destination)
    elif args.command=='index':
        from .retrieval import build_index
        result=build_index(out/'corpus.json',out/'index',dense=not args.lexical_only)
    elif args.command=='ask':
        from .service import Service,Question
        result=Service(out).ask(Question(question=args.question,as_of_date=args.date,
            document_id=args.document,article_number=args.article,mode='verified' if args.verified else 'research',
            generate=args.generate,top_k=args.top_k))
    elif args.command=='serve':
        import uvicorn
        from .api import create_app
        uvicorn.run(create_app(out),host='127.0.0.1',port=args.port)
        return
    elif args.command=='evaluate':
        from .evaluation import evaluate
        result=evaluate(args.dataset,args.report)
    print(json.dumps(result,ensure_ascii=False,indent=2,default=str))

if __name__=='__main__':
    main()
