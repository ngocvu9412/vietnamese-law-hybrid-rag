"""Synthetic fixtures only: none of these passages are actual legal authority."""
import hashlib
import json
from pathlib import Path

import fitz
import pytest

from vn_law.ingestion import ingest, parse_pages


def doc():
    return {"id": "synthetic-document", "title": "SYNTHETIC - KHÔNG PHẢI VĂN BẢN PHÁP LUẬT", "document_number": None}


def pages(*texts):
    return [{"page": i + 1, "text": text} for i, text in enumerate(texts)]


def reconstructed(record, source):
    return "".join(source[s["page"] - 1]["text"][s["start"]:s["end"]] for s in record["source_spans"])


def assert_provenance(parsed, source):
    for parent in parsed["parents"]:
        assert reconstructed(parent, source) == parent["text"]
        children = [c for c in parsed["chunks"] if c["parent_id"] == parent["id"]]
        assert "".join(c["original_text"] for c in children) == parent["text"]
    for child in parsed["chunks"]:
        assert reconstructed(child, source) == child["original_text"]
        assert child["embedding_text"].endswith(child["original_text"])


def test_articles_clauses_and_cross_page_exact_offsets():
    source = pages("SYNTHETIC\nChương I\nMục 1\nĐiều 1. Thử nghiệm\n1. Nội dung trang một\n",
                   "tiếp tục cùng khoản.\n2. Theo Điều 2 của Luật số 99/2099/QH99.\nĐiều 2. Ví dụ\n1. Kết thúc.\n")
    parsed = parse_pages(source, doc())
    articles = [p for p in parsed["parents"] if p["article_number"]]
    assert [p["article_number"] for p in articles] == ["1", "2"]
    assert articles[0]["start_page"] == 1 and articles[0]["end_page"] == 2
    assert articles[0]["chapter"] == "Chương I"
    assert articles[0]["section"] == "Mục 1"
    first_clause = next(c for c in parsed["chunks"] if c["clause_number"] == "1")
    assert first_clause["end_page"] == 2
    ref = parsed["relationships"][0]
    assert ref["type"] == "references" and ref["target_document_number"] == "99/2099/QH99"
    assert not ref["verified"]
    assert_provenance(parsed, source)
    assert parsed == parse_pages(source, doc())


def test_points_only_split_long_clauses_and_token_cap():
    source = pages("Điều 1. SYNTHETIC\n1. " + "từ " * 12 + "\na) " + "một " * 25 + ".\nb) " + "hai " * 25 + ".\n")
    parsed = parse_pages(source, doc(), max_words=20)
    assert {c["point_number"] for c in parsed["chunks"]} >= {"a", "b"}
    assert all(len(c["original_text"].split()) <= 20 for c in parsed["chunks"])
    assert any(c["chunk_level"] == "sentence_group" for c in parsed["chunks"])
    assert_provenance(parsed, source)


def test_short_clause_keeps_points_intact():
    source = pages("Điều 1. SYNTHETIC\n1. Ví dụ:\na) Một.\nb) Hai.\n")
    parsed = parse_pages(source, doc())
    clause = next(c for c in parsed["chunks"] if c["clause_number"] == "1")
    assert "a) Một" in clause["original_text"] and "b) Hai" in clause["original_text"]
    assert_provenance(parsed, source)


def test_quoted_amendment_does_not_become_independent_article():
    source = pages('Điều 1. SYNTHETIC\n1. Sửa đổi Điều 7 của Luật số 99/2099/QH99 như sau:\n“Điều 7. Trích dẫn giả lập\n1. Nội dung.\nĐiều 8. Nội dung bên trong trích dẫn.”\nĐiều 2. Kết thúc\n')
    parsed = parse_pages(source, doc())
    assert [p["article_number"] for p in parsed["parents"]] == ["1", "2"]
    assert "ambiguous_quoted_article_structure" in parsed["warnings"]
    assert any(r["type"] == "amends" and r["target_article_number"] == "7" for r in parsed["relationships"])
    assert_provenance(parsed, source)


def test_no_headings_and_duplicate_number_review():
    parsed = parse_pages(pages("SYNTHETIC plain text\n"), doc())
    assert parsed["parents"][0]["article_number"] is None
    assert "no_article_headings_detected" in parsed["warnings"]
    duplicated = parse_pages(pages("Điều 1. A\nĐiều 1. B\n"), doc())
    assert "duplicate_article_numbers" in duplicated["warnings"]


def make_pdf(path, texts=("SYNTHETIC - NOT LAW\n1. Test example.\n",)):
    with fitz.open() as pdf:
        for text in texts:
            page = pdf.new_page()
            if text:
                page.insert_text((72, 72), text)
        pdf.save(path)


def test_generated_pdf_roundtrip_immutable_and_release(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    path = data / "synthetic.pdf"
    make_pdf(path, ("SYNTHETIC - NOT LAW\n1. First example.\n", "2. Second example.\n"))
    before = path.read_bytes()
    output = tmp_path / "output"
    corpus = ingest(data, output)
    assert path.read_bytes() == before
    document = corpus["documents"][0]
    assert document["source_hash"] == hashlib.sha256(before).hexdigest()
    assert Path(document["source_path"]).is_absolute()
    assert document["pages"] == 2
    assert document["verification_status"] == "unverified"
    assert not document["validity_verified"]
    assert document["effective_date"] is None and document["expiry_date"] is None
    assert document["extraction_status"] == "extracted"
    extracted = []
    with fitz.open(path) as pdf:
        for i, artifact in enumerate(document["page_artifacts"]):
            page_data = json.loads((output / artifact).read_text(encoding="utf-8"))
            assert page_data["text"] == pdf[i].get_text("text", sort=False)
            assert page_data["blocks"]
            assert (output / artifact).with_suffix(".txt").read_bytes() == page_data["text"].encode("utf-8")
            extracted.append(page_data)
    assert_provenance(corpus, extracted)
    assert json.loads((output / "corpus.json").read_text(encoding="utf-8")) == corpus
    assert json.loads((output / "review_queue.json").read_text(encoding="utf-8")) == corpus["review_queue"]
    again = ingest(data, tmp_path / "again")
    assert corpus["release_id"] == again["release_id"]
    assert [c["id"] for c in corpus["chunks"]] == [c["id"] for c in again["chunks"]]
    assert ingest(data, tmp_path / "ocr", ocr=True)["release_id"] != corpus["release_id"]


def test_invalid_and_empty_pdf_quarantined(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "invalid.pdf").write_bytes(b"not a pdf")
    make_pdf(data / "blank.pdf", ("",))
    corpus = ingest(data, tmp_path / "out")
    assert len(corpus["documents"]) == 2
    assert not corpus["chunks"]
    assert all(d["extraction_status"] == "quarantined" for d in corpus["documents"])
    assert all(r["quarantined"] for r in corpus["review_queue"])
    assert any("invalid_or_unreadable_pdf" in str(d["warnings"]) for d in corpus["documents"])


def test_scanned_page_ocr_failure_has_explicit_reason(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    path = data / "scan.pdf"
    with fitz.open() as pdf:
        page = pdf.new_page()
        pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 50, 50), False)
        pix.clear_with(255)
        page.insert_image(fitz.Rect(50, 50, 200, 200), pixmap=pix)
        pdf.save(path)
    calls = []
    def no_ocr(self, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("synthetic missing vie traineddata")
    monkeypatch.setattr(fitz.Page, "get_textpage_ocr", no_ocr)
    result = ingest(data, tmp_path / "out", ocr=True)
    assert calls == [{"language": "vie+eng", "full": True, "dpi": 200,
                      "tessdata": str((tmp_path / "out" / "tessdata").resolve())}]
    assert not result["chunks"]
    assert "ocr_unavailable_or_failed" in str(result["documents"][0]["warnings"])
    native = ingest(data, tmp_path / "native")
    assert native["review_queue"][0]["quarantined"]


def test_heading_amendment_reference_and_number_gap():
    source = pages("Điều 1. Sửa đổi Điều 9 của Luật số 99/2099/QH99\nNội dung giả lập.\nĐiều 3. Kết thúc\n")
    result = parse_pages(source, doc())
    assert "article_number_gap_or_out_of_order_requires_review" in result["warnings"]
    assert any(r["type"] == "amends" and r["target_article_number"] == "9" for r in result["relationships"])
    assert_provenance(result, source)


def test_successful_ocr_preserves_native_and_selected_text(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    make_pdf(data / "blank.pdf", ("",))
    backing = fitz.open()
    backing.new_page().insert_text((72, 72), "SYNTHETIC OCR TEST - NOT LAW")
    def synthetic_ocr(self, **kwargs):
        textpage = backing[0].get_textpage()
        textpage.parent = self
        return textpage
    monkeypatch.setattr(fitz.Page, "get_textpage_ocr", synthetic_ocr)
    try:
        result = ingest(data, tmp_path / "out", ocr=True)
        document = result["documents"][0]
        assert document["extraction_status"] == "extracted"
        artifact = json.loads((tmp_path / "out" / document["page_artifacts"][0]).read_text(encoding="utf-8"))
        assert artifact["native_text"] == ""
        assert "SYNTHETIC OCR TEST" in artifact["text"]
        assert artifact["extraction_method"] == "ocr"
        assert any("ocr_unreviewed" in w for w in document["warnings"])
    finally:
        backing.close()


def test_missing_input_and_same_output_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        ingest(tmp_path / "missing", tmp_path / "out")
    with pytest.raises(ValueError):
        ingest(tmp_path, tmp_path)


def test_signature_overlay_ocr_and_resumable_cache(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    path = data / "signature.pdf"
    make_pdf(path, ("Signed by SYNTHETIC TEST ONLY",))
    original = path.read_bytes()
    out = tmp_path / "output"
    native = ingest(data, out)
    assert native["documents"][0]["extraction_status"] == "quarantined"
    assert not native["chunks"]
    tessdata = tmp_path / "custom-tessdata"
    tessdata.mkdir()
    monkeypatch.setenv("VN_LAW_TESSDATA", str(tessdata))
    backing = fitz.open()
    backing_page = backing.new_page()
    backing_page.insert_text((72, 72), "SYNTHETIC OCR CONTENT NOT LEGAL AUTHORITY " * 5)
    calls = []
    def fake_ocr(self, **kwargs):
        calls.append(kwargs)
        tp = backing_page.get_textpage()
        tp.parent = self
        return tp
    monkeypatch.setattr(fitz.Page, "get_textpage_ocr", fake_ocr)
    try:
        result = ingest(data, out, ocr=True)
        assert len(calls) == 1
        assert calls[0]["tessdata"] == str(tessdata.resolve())
        document = result["documents"][0]
        assert document["extraction_status"] == "extracted"
        assert "ocr_tables_flattened" in str(document["warnings"])
        artifact = json.loads((out / document["page_artifacts"][0]).read_text(encoding="utf-8"))
        assert artifact["native_text"].startswith("Signed by")
        assert artifact["extraction_method"] == "ocr"
        assert not artifact["table_structure_preserved"]
        again = ingest(data, out, ocr=True)
        assert len(calls) == 1
        assert again["chunks"] == result["chunks"]
        assert again["release_id"] == result["release_id"]
        # Changing a language-model version invalidates the extraction cache.
        (tessdata / "vie.traineddata").write_bytes(b"synthetic model fingerprint only")
        changed = ingest(data, out, ocr=True)
        assert len(calls) == 2
        assert changed["release_id"] != result["release_id"]
        assert path.read_bytes() == original
        assert changed["ingestion_progress"]["complete"]
    finally:
        backing.close()


def test_document_checkpoint_survives_interruption(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    make_pdf(data / "a.pdf")
    make_pdf(data / "b.pdf")
    out = tmp_path / "out"
    original_open = fitz.open
    calls = []
    def interrupted(path, *args, **kwargs):
        calls.append(Path(path).name)
        if Path(path).name == "b.pdf":
            raise KeyboardInterrupt("synthetic interruption")
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(fitz, "open", interrupted)
    with pytest.raises(KeyboardInterrupt):
        ingest(data, out)
    partial = json.loads((out / "corpus.json").read_text(encoding="utf-8"))
    assert partial["ingestion_progress"] == {"completed_documents": 1, "total_documents": 2, "complete": False}
    calls.clear()
    def resumed(path, *args, **kwargs):
        calls.append(Path(path).name)
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(fitz, "open", resumed)
    result = ingest(data, out)
    assert calls == ["b.pdf"]
    assert result["ingestion_progress"]["complete"]
    assert len(result["documents"]) == 2
