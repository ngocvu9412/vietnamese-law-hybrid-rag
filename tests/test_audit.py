"""Synthetic provenance audit fixtures, not real legal evidence."""
import hashlib
import json
from vn_law.audit import audit

def test_audit_detects_source_and_span_corruption(tmp_path):
    source=tmp_path/'source.pdf'; source.write_bytes(b'synthetic test fixture')
    (tmp_path/'page.json').write_text(json.dumps({'text':'Synthetic text'}),encoding='utf-8')
    spans=[{'page':1,'start':0,'end':14}]
    corpus={'release_id':'synthetic','documents':[{'id':'d','source_path':str(source),'source_hash':hashlib.sha256(source.read_bytes()).hexdigest(),'page_artifacts':['page.json']}],
      'parents':[{'id':'p','document_id':'d','text':'Synthetic text','source_spans':spans}],
      'chunks':[{'id':'c','parent_id':'p','document_id':'d','original_text':'Synthetic text','source_spans':spans}]}
    path=tmp_path/'corpus.json'; path.write_text(json.dumps(corpus),encoding='utf-8')
    assert audit(path)['passed']
    source.write_bytes(b'changed')
    corpus['chunks'][0]['original_text']='unsupported text'
    path.write_text(json.dumps(corpus),encoding='utf-8')
    errors=audit(path)['errors']
    assert {e['error'] for e in errors}=={'source_hash_mismatch_or_missing','span_text_mismatch'}
