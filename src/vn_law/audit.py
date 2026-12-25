"""Audit hashes and extraction-span fidelity, not OCR or legal correctness."""
from pathlib import Path
import hashlib
import json


def audit(corpus_path:Path)->dict:
    corpus=json.loads(corpus_path.read_text(encoding='utf-8'))
    docs={d['id']:d for d in corpus['documents']}
    parents={p['id']:p for p in corpus['parents']}
    errors=[]
    for doc in docs.values():
        p=Path(doc['source_path'])
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=doc['source_hash']:
            errors.append({'id':doc['id'],'error':'source_hash_mismatch_or_missing'})
    page_cache={}
    for kind,records,text_key in [('parent',corpus['parents'],'text'),('child',corpus['chunks'],'original_text')]:
        for row in records:
            doc=docs[row['document_id']]
            if kind=='child' and parents[row['parent_id']]['document_id']!=row['document_id']:
                errors.append({'id':row['id'],'error':'cross_document_parent'})
            fragments=[]
            for span in row.get('source_spans',[]):
                key=(doc['id'],span['page'])
                if key not in page_cache:
                    artifact=doc['page_artifacts'][span['page']-1]
                    page_cache[key]=json.loads((corpus_path.parent/artifact).read_text(encoding='utf-8'))['text']
                text=page_cache[key]
                if not 0<=span['start']<=span['end']<=len(text):
                    errors.append({'id':row['id'],'error':'invalid_offset'})
                fragments.append(text[span['start']:span['end']])
            if ''.join(fragments)!=row[text_key]:
                errors.append({'id':row['id'],'error':'span_text_mismatch'})
    return {'release_id':corpus['release_id'],'documents':len(docs),'parents':len(parents),
            'children':len(corpus['chunks']),'errors':errors,'passed':not errors,
            'scope':'raw hashes and exact extracted-text spans only; not OCR accuracy or legal validity'}
