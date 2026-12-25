"""Conservative metadata candidates from first-page extraction; never legal verification."""
from __future__ import annotations
import hashlib
import json
import re
from pathlib import Path

NUMBER = re.compile(r'(?<!\d)(\d{1,3}/20\d{2}/QH\d{1,2})(?!\d)',re.I)

def enrich(corpus_path:Path, output_path:Path|None=None)->dict:
    corpus=json.loads(corpus_path.read_text(encoding='utf-8'))
    changed=0
    plan_path=corpus_path.parent/'rename-plan.json'
    plan=json.loads(plan_path.read_text(encoding='utf-8')) if plan_path.exists() else {}
    naming={e['sha256']:e for e in plan.get('entries',[])} if plan.get('status')=='applied' else {}
    for doc in corpus['documents']:
        entry=naming.get(doc.get('source_hash'))
        if entry and entry.get('title'):
            doc['title']=entry['title']
            doc['document_number']=entry.get('document_number') or doc.get('document_number')
            doc['title_provenance']={'status':'source_transcribed_unverified','evidence':entry.get('source_title_excerpt'),'rename_manifest':'rename-plan.json'}
            changed+=1
            continue
        artifacts=doc.get('page_artifacts',[])
        if not artifacts: continue
        page=json.loads((corpus_path.parent/artifacts[0]).read_text(encoding='utf-8'))
        text=page['text']
        match=NUMBER.search(text)
        if match:
            doc['document_number']=match.group(1).upper()
            doc['document_number_provenance']={'page':1,'start':match.start(),'end':match.end(),'status':'extracted_unverified'}
        lines=text.splitlines(keepends=True)
        offset=0
        for i,line in enumerate(lines):
            # A standalone law heading avoids taking quoted amending text as the title.
            if line.strip().upper() in ('LUẬT','LUAT','BỘ LUẬT','BO LUAT'):
                chosen=[line.strip()]
                for nxt in lines[i+1:i+9]:
                    stripped=nxt.strip()
                    if not stripped: continue
                    if re.match(r'^(Căn c|Can c|Quốc hội|Quoc hoi|Chương|CHƯƠNG|Điều|DIEU)',stripped): break
                    if sum(c.isalpha() for c in stripped)<4: continue
                    # Stamp dates and mixed-case annotations are not a legal title.
                    letters=''.join(c for c in stripped if c.isalpha())
                    if not letters.isupper():
                        if len(chosen)>1: break
                        continue
                    chosen.append(stripped)
                if len(chosen)>1:
                    doc['title']=' '.join(chosen)
                    doc['title_provenance']={'page':1,'start':offset,'status':'ocr_candidate_unverified'}
                    changed+=1
                break
            offset+=len(line)
    documents={d['id']:d for d in corpus['documents']}
    for chunk in corpus['chunks']:
        doc=documents[chunk['document_id']]
        # Context labels remain separate from original text and source spans.
        chunk['embedding_text']=f"Văn bản: {doc['title']} | Số: {doc.get('document_number') or 'chưa xác minh'} | Điều: {chunk.get('article_number') or '?'} | Khoản: {chunk.get('clause_number') or ''} | Điểm: {chunk.get('point_number') or ''}\n{chunk['original_text']}"
    corpus['enrichment_version']='metadata-candidates-v1'
    corpus['base_release_id']=corpus.get('base_release_id',corpus['release_id'])
    material=json.dumps({'base':corpus['base_release_id'],'documents':corpus['documents'],'enrichment':'metadata-candidates-v1'},ensure_ascii=False,sort_keys=True)
    corpus['release_id']=hashlib.sha256(material.encode()).hexdigest()
    out=output_path or corpus_path
    out.write_text(json.dumps(corpus,ensure_ascii=False,indent=2),encoding='utf-8')
    return {'title_candidates':changed,'document_number_candidates':sum(bool(d.get('document_number')) for d in corpus['documents']),'release_id':corpus['release_id']}
