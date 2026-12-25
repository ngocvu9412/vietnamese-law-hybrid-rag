"""Synthetic metadata fixtures; no assertion of real legal accuracy."""
import json
from vn_law.metadata import enrich

def test_metadata_preserves_source_and_is_idempotent(tmp_path):
    text='Luật số: 99/2026/QH16\nLUẬT\nVÍ DỤ TỔNG HỢP\nCăn cứ Hiến pháp\nĐiều 1. Ví dụ\n'
    (tmp_path/'page.json').write_text(json.dumps({'text':text}),encoding='utf-8')
    original='1. Nội dung giả lập dùng cho kiểm thử.'
    corpus={'release_id':'synthetic','documents':[{'id':'d','title':'raw','page_artifacts':['page.json'],'validity_verified':False}], 'chunks':[{'id':'c','document_id':'d','original_text':original,'article_number':'1'}]}
    path=tmp_path/'corpus.json'; path.write_text(json.dumps(corpus),encoding='utf-8')
    first=enrich(path); second=enrich(path)
    result=json.loads(path.read_text(encoding='utf-8'))
    assert first['release_id']==second['release_id']
    assert result['documents'][0]['document_number']=='99/2026/QH16'
    assert result['documents'][0]['title']=='LUẬT VÍ DỤ TỔNG HỢP'
    assert result['chunks'][0]['original_text']==original
    assert not result['documents'][0]['validity_verified']
