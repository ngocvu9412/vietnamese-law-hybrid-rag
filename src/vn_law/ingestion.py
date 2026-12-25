"""Read-only PDF ingestion with exact, page-local character provenance.

Offsets are Python string offsets (end-exclusive), pages are one-based. Extracted
text is the source for offsets, not a claim that PDF reading order is verified.
Neither extraction nor OCR verifies authenticity, legal structure or validity.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PARSER_VERSION = "2"
OCR_DPI = 200
LOW_TEXT_CHARS = 300
MAX_WORDS = 350
ARTICLE = re.compile(r"^[ \t]*(?:[“\"])?Điều[ \t]+(\d+[a-zđ]?)(?=[.\s:])[^\n]*", re.M | re.I)
CLAUSE = re.compile(r"^[ \t]*(\d+)[.)][ \t]+", re.M)
POINT = re.compile(r"^[ \t]*([a-zđ])[)][ \t]+", re.M | re.I)
CHAPTER = re.compile(r"^[ \t]*Chương[ \t]+[^\n]+", re.M | re.I)
SECTION = re.compile(r"^[ \t]*Mục[ \t]+[^\n]+", re.M | re.I)
NUMBER = re.compile(r"^\s*Số\s*:\s*([^\s,;]+)", re.M | re.I)
REFERENCE = re.compile(r"\bĐiều\s+(\d+[a-zđ]?)(?!\w)", re.I)


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _spans(pages: list[dict], start: int, end: int) -> list[dict]:
    result = []
    offset = 0
    for page in pages:
        length = len(page["text"])
        lo, hi = max(start, offset), min(end, offset + length)
        if lo < hi:
            result.append({"page": page["page"], "start": lo - offset, "end": hi - offset})
        offset += length
    return result


def _split_long(text: str, start: int, end: int, max_words: int) -> list[tuple[int, int]]:
    """Prefer sentence ends, falling back to token boundaries; discard nothing."""
    result = []
    while start < end:
        tokens = list(re.finditer(r"\S+", text[start:end]))
        if len(tokens) <= max_words:
            result.append((start, end))
            break
        hard_end = start + tokens[max_words].start()
        sentence_ends = list(re.finditer(r"[.!?;][\"”’)]*\s+", text[start:hard_end]))
        # Do not create tiny fragments merely because an early abbreviation exists.
        candidates = [start + m.end() for m in sentence_ends
                      if len(text[start:start + m.end()].split()) >= max_words // 2]
        stop = candidates[-1] if candidates else hard_end
        result.append((start, stop))
        start = stop
    return result


def _units(text: str, start: int, end: int, pattern: re.Pattern) -> list[tuple[int, int, str | None]]:
    matches = list(pattern.finditer(text, start, end))
    result = []
    if not matches:
        return [(start, end, None)]
    if start < matches[0].start():
        result.append((start, matches[0].start(), None))
    for i, match in enumerate(matches):
        result.append((match.start(), matches[i + 1].start() if i + 1 < len(matches) else end,
                       match.group(1)))
    return result


def parse_pages(pages: list[dict], document: dict, max_words: int = MAX_WORDS) -> dict:
    """Parse already-extracted pages; useful for labelled fixtures and auditing.

    Return parents, chunks, relationships and warnings. No source normalization
    occurs. Quoted article headings remain inside their containing parent.
    """
    if max_words < 2:
        raise ValueError("max_words must be at least 2")
    text = "".join(p["text"] for p in pages)
    warnings: list[str] = []
    candidates = {m.start(): m for m in ARTICLE.finditer(text)}
    headings = []
    curly_depth = 0
    straight_open = False
    position = 0
    for line in text.splitlines(keepends=True):
        match = candidates.get(position)
        if match:
            quoted = curly_depth > 0 or straight_open or line.lstrip().startswith(('“', '"'))
            if quoted:
                warnings.append("ambiguous_quoted_article_structure")
            else:
                headings.append(match)
        curly_depth = max(0, curly_depth + line.count('“') - line.count('”'))
        if line.count('"') % 2:
            straight_open = not straight_open
        position += len(line)
    if curly_depth or straight_open:
        warnings.append("unbalanced_quotes_structure_requires_review")
    numbers = [m.group(1) for m in headings]
    if len(numbers) != len(set(numbers)):
        warnings.append("duplicate_article_numbers")
    numeric = [int(number) for number in numbers if number.isdecimal()]
    if any(right != left + 1 for left, right in zip(numeric, numeric[1:])):
        warnings.append("article_number_gap_or_out_of_order_requires_review")
    if not headings and text.strip():
        warnings.append("no_article_headings_detected")

    # Chapter/section transitions terminate the preceding article. The transition
    # itself is retained in a separate unnumbered parent rather than discarded.
    boundaries: dict[int, Any] = {0: None}
    for match in headings:
        boundaries[match.start()] = match
    # A chapter-like line inside quoted amendments is conservatively kept intact.
    if "ambiguous_quoted_article_structure" not in warnings:
        for pattern in (CHAPTER, SECTION):
            for match in pattern.finditer(text):
                boundaries.setdefault(match.start(), None)
    starts = sorted(boundaries)
    parents, chunks, relationships = [], [], []
    chapter = section = None
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(text)
        if start == end or not text[start:end].strip():
            continue
        heading_match = boundaries[start]
        if CHAPTER.match(text, start):
            chapter = CHAPTER.match(text, start).group().strip()
            section = None
        if SECTION.match(text, start):
            section = SECTION.match(text, start).group().strip()
        article = heading_match.group(1) if heading_match else None
        heading = heading_match.group().strip() if heading_match else text[start:end].splitlines()[0].strip()
        spans = _spans(pages, start, end)
        parent_id = "parent_" + _hash(f"{document['id']}:{start}:{end}")[:24]
        parent = {"id": parent_id, "document_id": document["id"], "article_number": article,
                  "heading": heading, "text": text[start:end], "start_page": spans[0]["page"],
                  "end_page": spans[-1]["page"], "source_spans": spans,
                  "chapter": chapter, "section": section}
        parents.append(parent)
        ambiguous = bool(ARTICLE.search(text, start + 1, end))
        if ambiguous:
            warnings.append("ambiguous_structure_children_unlabelled")
        clauses = [(start, end, None)] if ambiguous else _units(text, start, end, CLAUSE)
        for cstart, cend, clause in clauses:
            # Preserve whole clauses unless they exceed the configured budget.
            points = [(cstart, cend, None)]
            if not ambiguous and (len(text[cstart:cend].split()) > max_words or clause is None):
                points = _units(text, cstart, cend, POINT)
            for pstart, pend, point in points:
                pieces = _split_long(text, pstart, pend, max_words)
                for lo, hi in pieces:
                    child_spans = _spans(pages, lo, hi)
                    provision_id = "provision_" + _hash(f"{document['id']}:{pstart}:{pend}")[:24]
                    prefix = " | ".join(str(x) for x in (document["title"], document.get("document_number"),
                                                       chapter, section, heading,
                                                       f"Khoản {clause}" if clause else None,
                                                       f"Điểm {point}" if point else None) if x)
                    chunks.append({"id": "chunk_" + _hash(f"{document['id']}:{lo}:{hi}")[:24],
                                   "parent_id": parent_id, "document_id": document["id"],
                                   "provision_id": provision_id, "article_number": article,
                                   "clause_number": clause, "point_number": point,
                                   "original_text": text[lo:hi], "embedding_text": prefix + "\n" + text[lo:hi],
                                   "start_page": child_spans[0]["page"], "end_page": child_spans[-1]["page"],
                                   "source_spans": child_spans, "sequence_index": len(chunks),
                                   "chunk_level": "sentence_group" if len(pieces) > 1 else
                                   "point" if point else "clause" if clause else "article" if article else "text"})
        # Evidence is the exact source line, not an inferred resolved target.
        cursor = start
        for line in text[start:end].splitlines(keepends=True):
            for ref in REFERENCE.finditer(line):
                absolute = cursor + ref.start()
                if heading_match:
                    own_label = REFERENCE.search(heading_match.group())
                    if own_label and absolute == heading_match.start() + own_label.start():
                        continue
                before = line[:ref.start()]
                explicit = re.search(r"(?:Sửa đổi|Bổ sung)(?:,\s*bổ sung)?\s+(?:(?:khoản\s+\d+|điểm\s+[a-zđ])\s+)*$", before, re.I)
                target = re.search(r"\b(?:Luật|Nghị định|Thông tư|Bộ luật|Nghị quyết)\s+(?:số\s+)?(\d+/[\wĐđ/-]+)", line[ref.end():], re.I)
                relationships.append({"source_parent_id": parent_id, "target_article_number": ref.group(1),
                                      "target_document_number": target.group(1) if target else None,
                                      "type": "amends" if explicit else "references",
                                      "evidence": line, "verified": False})
            cursor += len(line)
    return {"parents": parents, "chunks": chunks, "relationships": relationships,
            "warnings": sorted(set(warnings))}


def ingest(data_dir: Path, output_dir: Path, ocr: bool = False) -> dict:
    """Ingest PDFs without modifying originals. Quarantined files yield no chunks.

    Page JSON artifacts contain native_text, exact selected text, native blocks,
    selected blocks, dimensions and OCR provenance; .txt files match text exactly.
    Review queue is a JSON list. All extracted documents require human review.
    """
    import fitz

    data_dir, output_dir = Path(data_dir).resolve(), Path(output_dir).resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"PDF data directory does not exist: {data_dir}")
    if data_dir == output_dir:
        raise ValueError("output_dir must differ from the immutable data directory")
    files = sorted((p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"),
                   key=lambda p: p.relative_to(data_dir).as_posix())
    tessdata = Path(os.environ.get("VN_LAW_TESSDATA", str(output_dir / "tessdata"))).resolve()
    models = {}
    if ocr:
        for language in ("vie", "eng"):
            model = tessdata / f"{language}.traineddata"
            models[language] = hashlib.sha256(model.read_bytes()).hexdigest() if model.is_file() else "missing"
    config = {"parser_version": PARSER_VERSION, "max_words": MAX_WORDS, "ocr": ocr,
              "ocr_language": "vie+eng", "ocr_dpi": OCR_DPI, "ocr_full": True,
              "low_text_chars": LOW_TEXT_CHARS, "sort_text": False,
              "pymupdf_version": getattr(fitz, "VersionBind", "unknown"),
              "ocr_engine": "MuPDF bundled Tesseract",
              "ocr_engine_build": getattr(fitz, "VersionFitz", "unknown"),
              "ocr_models_sha256": models}
    now = datetime.now(timezone.utc).isoformat()
    corpus = {"schema_version": "1", "release_id": "", "created_at": now,
              "parser_version": PARSER_VERSION, "documents": [], "parents": [], "chunks": [],
              "relationships": [], "review_queue": []}
    corpus["parser_config"] = config
    corpus["artifact_role"] = "staging_ingestion_not_application_store"
    manifest = []
    for path in files:
        raw_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        relative = path.relative_to(data_dir).as_posix()
        doc_id = "doc_" + _hash(raw_hash + ":" + relative)[:24]
        cache_key = _hash(_canonical({"sha256": raw_hash, "config": config, "path": relative}))
        cache_path = output_dir / "extraction_cache" / f"{cache_key}.json"
        cached = None
        try:
            candidate = json.loads(cache_path.read_text(encoding="utf-8"))
            if candidate["cache_key"] == cache_key and all(
                (output_dir / a).is_file() and (output_dir / a).with_suffix(".txt").is_file()
                for a in candidate["document"]["page_artifacts"]
            ):
                cached = candidate
        except (OSError, ValueError, KeyError, TypeError):
            pass
        if cached is not None:
            cached["document"]["source_path"] = str(path)
            cached["review"]["source_path"] = str(path)
            corpus["documents"].append(cached["document"])
            corpus["review_queue"].append(cached["review"])
            for key in ("parents", "chunks", "relationships"):
                corpus[key].extend(cached["parsed"][key])
            manifest.append({"path": relative, "sha256": raw_hash})
            _checkpoint(output_dir, corpus, config, manifest, len(files))
            print(f"[{len(manifest)}/{len(files)}] cached {relative}", flush=True)
            continue
        print(f"[{len(manifest) + 1}/{len(files)}] extracting {relative}", flush=True)
        document = {"id": doc_id, "title": path.stem, "document_number": None,
                    "source_path": str(path.resolve()), "source_hash": raw_hash,
                    "collected_at": now, "verification_status": "unverified",
                    "effective_date": None, "expiry_date": None, "validity_verified": False,
                    "pages": 0, "extraction_status": "quarantined", "warnings": [],
                    "page_artifacts": []}
        warnings = document["warnings"]
        pages = []
        quarantine = False
        parsed = {"parents": [], "chunks": [], "relationships": []}
        try:
            with fitz.open(path) as pdf:
                document["pages"] = len(pdf)
                if pdf.needs_pass:
                    raise ValueError("encrypted_pdf_password_required")
                for page_index, page in enumerate(pdf):
                    flags = fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
                    native = page.get_text("text", sort=False)
                    native_blocks = page.get_text("dict", flags=flags, sort=False)["blocks"]
                    text, blocks, method = native, native_blocks, "native"
                    images = page.get_images(full=True)
                    signature = bool(re.search(r"ký bởi|người ký|thời gian ký|signed by|signature", native, re.I))
                    low_text_scan = len(native.strip()) < LOW_TEXT_CHARS and (bool(images) or signature)
                    if low_text_scan:
                        warnings.append(f"page_{page_index + 1}:low_text_or_signature_overlay_requires_ocr")
                    if not native.strip() or low_text_scan:
                        if ocr:
                            try:
                                tp = page.get_textpage_ocr(language="vie+eng", dpi=OCR_DPI,
                                                           full=True, tessdata=str(tessdata))
                                text = page.get_text("text", textpage=tp, sort=False)
                                blocks = page.get_text("dict", textpage=tp, flags=flags, sort=False)["blocks"]
                                method = "ocr"
                                warnings.append(f"page_{page_index + 1}:ocr_unreviewed_quality_unknown")
                                warnings.append(f"page_{page_index + 1}:ocr_tables_flattened_structure_not_preserved")
                                if low_text_scan and len(text.strip()) < LOW_TEXT_CHARS:
                                    warnings.append(f"page_{page_index + 1}:ocr_low_text_requires_manual_review")
                            except Exception as exc:
                                quarantine = True
                                warnings.append(f"page_{page_index + 1}:ocr_unavailable_or_failed:{type(exc).__name__}:{exc}")
                        elif low_text_scan:
                            quarantine = True
                            warnings.append(f"page_{page_index + 1}:ocr_required_but_disabled")
                        if not text.strip():
                            warnings.append(f"page_{page_index + 1}:no_extractable_text")
                            if images:
                                quarantine = True
                                warnings.append(f"page_{page_index + 1}:image_only_page_requires_ocr_review")
                    elif images:
                        warnings.append(f"page_{page_index + 1}:mixed_text_images_check_for_unextracted_content")
                    if '\ufffd' in text:
                        warnings.append(f"page_{page_index + 1}:replacement_characters_require_review")
                    # Retain native geometry. Complex tables/reading order require review;
                    # never assert that reconstructed rows or columns are authoritative.
                    if page.get_drawings():
                        warnings.append(f"page_{page_index + 1}:vector_layout_or_table_requires_review")
                    page_data = {"page": page_index + 1, "text": text, "native_text": native,
                                 "blocks": blocks, "native_blocks": native_blocks,
                                 "width": page.rect.width, "height": page.rect.height,
                                 "rotation": page.rotation, "image_count": len(images),
                                 "extraction_method": method,
                                 "verification_status": "unverified",
                                 "table_structure_preserved": False,
                                 "ocr_config": config if method == "ocr" else None}
                    pages.append(page_data)
        except Exception as exc:
            quarantine = True
            warnings.append(f"invalid_or_unreadable_pdf:{type(exc).__name__}:{exc}")
        if not any(p["text"].strip() for p in pages):
            quarantine = True
            warnings.append("no_extractable_text_document")
        for page_data in pages:
            artifact = Path("pages") / doc_id / f"page-{page_data['page']:04d}"
            _write_json(output_dir / artifact.with_suffix(".json"), page_data)
            (output_dir / artifact.with_suffix(".txt")).write_bytes(page_data["text"].encode("utf-8"))
            document["page_artifacts"].append(artifact.with_suffix(".json").as_posix())
        if not quarantine:
            document["extraction_status"] = "extracted"
            first_text = "".join(p["text"] for p in pages[:2])
            number_match = NUMBER.search(first_text)
            if number_match:
                document["document_number"] = number_match.group(1)
            parsed = parse_pages(pages, document)
            for key in ("parents", "chunks", "relationships"):
                corpus[key].extend(parsed[key])
            warnings.extend(parsed["warnings"])
        warnings.extend(["automatic_extraction_not_reviewed", "layout_and_table_reading_order_unverified"])
        document["warnings"] = sorted(set(warnings))
        corpus["documents"].append(document)
        corpus["review_queue"].append({"id": "review_" + doc_id, "document_id": doc_id,
                                       "source_path": document["source_path"], "status": "pending",
                                       "quarantined": quarantine, "reasons": document["warnings"]})
        manifest.append({"path": relative, "sha256": raw_hash})
        # Retry transient OCR failures instead of reusing them indefinitely.
        if not any("ocr_unavailable_or_failed" in w for w in document["warnings"]):
            _write_json(cache_path, {"cache_key": cache_key, "document": document,
                                    "parsed": parsed, "review": corpus["review_queue"][-1]})
        _checkpoint(output_dir, corpus, config, manifest, len(files))
        print(f"[{len(manifest)}/{len(files)}] complete {relative}: "
              f"{document['pages']} pages, {document['extraction_status']}", flush=True)
    _checkpoint(output_dir, corpus, config, manifest, len(files))
    return corpus


def _checkpoint(output_dir: Path, corpus: dict, config: dict, manifest: list, total: int) -> None:
    corpus["ingestion_progress"] = {"completed_documents": len(manifest), "total_documents": total,
                                    "complete": len(manifest) == total}
    corpus["release_id"] = _hash(_canonical({"config": config, "documents": manifest}))
    _write_json(output_dir / "corpus.json", corpus)
    _write_json(output_dir / "review_queue.json", corpus["review_queue"])


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Create unverified legal-PDF staging artifacts")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ocr", action="store_true")
    args = parser.parse_args()
    result = ingest(args.data, args.output, ocr=args.ocr)
    print(json.dumps({"documents": len(result["documents"]),
                      "pages": sum(d["pages"] for d in result["documents"]),
                      "chunks": len(result["chunks"]),
                      "quarantined": sum(r["quarantined"] for r in result["review_queue"])}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
