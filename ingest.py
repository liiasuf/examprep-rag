from __future__ import annotations

import base64
import hashlib
import json
import os
import re
from dataclasses import dataclass, asdict
from pathlib import Path

import docx
from pptx import Presentation
from pptx.util import Pt
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MAX_CHUNK_CHARS = 1200
MIN_CHUNK_CHARS = 80
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass
class Chunk:
    chunk_id: str
    source: str
    heading_path: str
    text: str
    char_count: int
    source_type: str  # "docx" | "pptx" | "image"


def _make_chunk_id(source: str, heading_path: str, idx: int) -> str:
    raw = f"{source}|{heading_path}|{idx}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]


def split_section(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    parts, buf = [], ""
    for p in text.split("\n"):
        if len(buf) + len(p) + 1 > max_chars and buf:
            parts.append(buf)
            buf = p
        else:
            buf = f"{buf}\n{p}" if buf else p
    if buf:
        parts.append(buf)
    return parts


# ── DOCX ──────────────────────────────────────────────────────────────────────

def _heading_level(style_name: str) -> int | None:
    m = re.match(r"Heading (\d)", style_name or "")
    if m:
        return int(m.group(1))
    if style_name == "Title":
        return 0
    return None


def _parse_docx_to_sections(path: Path) -> list[tuple[str, str]]:
    document = docx.Document(str(path))
    sections: list[tuple[str, str]] = []
    heading_stack: list[str] = []
    current_text: list[str] = []

    def flush():
        text = "\n".join(t for t in current_text if t.strip())
        if text.strip():
            sections.append((" > ".join(heading_stack) or "(без заголовка)", text))
        current_text.clear()

    for para in document.paragraphs:
        level = _heading_level(para.style.name if para.style else "")
        text = para.text.strip()
        if level is not None and text:
            flush()
            if level == 0:
                heading_stack = [text]
            else:
                padded = (heading_stack + ["…"] * level)[: level - 1]
                heading_stack = padded + [text]
        elif text:
            current_text.append(text)
    flush()

    for table in document.tables:
        rows_text = []
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            if any(cells):
                rows_text.append(" | ".join(cells))
        if rows_text:
            heading = heading_stack[-1] if heading_stack else "Таблица"
            sections.append((heading, "\n".join(rows_text)))

    return sections


def ingest_docx(path: Path) -> list[Chunk]:
    sections = _parse_docx_to_sections(path)
    chunks: list[Chunk] = []
    for heading_path, section_text in sections:
        for piece in split_section(section_text):
            if len(piece.strip()) < MIN_CHUNK_CHARS:
                continue
            cid = _make_chunk_id(path.name, heading_path, len(chunks))
            chunks.append(Chunk(
                chunk_id=cid, source=path.name, heading_path=heading_path,
                text=piece.strip(), char_count=len(piece.strip()), source_type="docx",
            ))
    return chunks


# ── PPTX ──────────────────────────────────────────────────────────────────────

def ingest_pptx(path: Path) -> list[Chunk]:
    prs = Presentation(str(path))
    chunks: list[Chunk] = []

    for slide_num, slide in enumerate(prs.slides, 1):
        title = ""
        body_parts: list[str] = []

        for shape in slide.shapes:
            if not shape.has_text_frame:
                continue
            text = shape.text_frame.text.strip()
            if not text:
                continue
            # заголовок — первый shape с placeholder типа TITLE или CENTER_TITLE
            if hasattr(shape, "placeholder_format") and shape.placeholder_format is not None:
                ph_idx = shape.placeholder_format.idx
                if ph_idx == 0 and not title:
                    title = text
                    continue
            body_parts.append(text)

        heading_path = f"Слайд {slide_num}" + (f" — {title}" if title else "")
        section_text = "\n".join(body_parts)

        for piece in split_section(section_text):
            if len(piece.strip()) < MIN_CHUNK_CHARS:
                continue
            cid = _make_chunk_id(path.name, heading_path, len(chunks))
            chunks.append(Chunk(
                chunk_id=cid, source=path.name, heading_path=heading_path,
                text=piece.strip(), char_count=len(piece.strip()), source_type="pptx",
            ))
    return chunks


# ── IMAGE (tesseract OCR — локально, без API) ─────────────────────────────────
#
# Стратегия: сначала пробуем vision через LM Studio (если модель поддерживает).
# Если модель не поддерживает изображения (большинство text-only моделей) —
# автоматический fallback на pytesseract: бесплатный локальный OCR,
# не требует интернета и внешних ключей.
# Для установки tesseract:
#   macOS:   brew install tesseract tesseract-lang
#   Ubuntu:  sudo apt install tesseract-ocr tesseract-ocr-rus

_VISION_PROMPT = (
    "Извлеки весь текст с изображения максимально полно и точно. "
    "Включи рукописные записи, текст на доске, формулы (запиши их текстом/LaTeX), "
    "подписи к схемам. Верни только извлечённый текст, без пояснений от себя."
)

_MIME = {
    ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".png": "image/png", ".webp": "image/webp", ".bmp": "image/bmp",
}


def _ocr_via_tesseract(path: Path) -> str:
    """Локальный OCR через tesseract — не требует API, работает офлайн."""
    try:
        import pytesseract
        from PIL import Image
        img = Image.open(path)
        # rus+eng — покрывает смешанные конспекты; убери lang если только латиница
        text = pytesseract.image_to_string(img, lang="rus+eng")
        return text.strip()
    except Exception as exc:
        print(f"    [OCR] tesseract недоступен: {exc}")
        return ""


def _ocr_via_vision_api(path: Path) -> str:
    """OCR через vision-модель в LM Studio (если она поддерживает изображения)."""
    client = OpenAI(
        base_url=os.environ.get("LLM_BASE_URL"),
        api_key=os.environ.get("LLM_API_KEY", "not-needed"),
    )
    model = os.environ.get("LLM_MODEL", "gpt-4o-mini")
    img_data = base64.b64encode(path.read_bytes()).decode("utf-8")
    mime = _MIME.get(path.suffix.lower(), "image/jpeg")
    resp = client.chat.completions.create(
        model=model,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{img_data}"}},
                {"type": "text", "text": _VISION_PROMPT},
            ],
        }],
        temperature=0.0,
    )
    return resp.choices[0].message.content.strip()


def ingest_image(path: Path) -> list[Chunk]:
    # пробуем vision API если явно указан VISION_MODEL в .env
    vision_model = os.environ.get("VISION_MODEL", "")
    extracted = ""

    if vision_model:
        try:
            client = OpenAI(
                base_url=os.environ.get("LLM_BASE_URL"),
                api_key=os.environ.get("LLM_API_KEY", "not-needed"),
            )
            img_data = base64.b64encode(path.read_bytes()).decode("utf-8")
            mime = _MIME.get(path.suffix.lower(), "image/jpeg")
            resp = client.chat.completions.create(
                model=vision_model,
                messages=[{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{img_data}"}},
                    {"type": "text", "text": _VISION_PROMPT},
                ]}],
                temperature=0.0,
            )
            extracted = resp.choices[0].message.content.strip()
            print(f"    [OCR] vision API ({vision_model})")
        except Exception as exc:
            print(f"    [OCR] vision API недоступен ({exc}), fallback → tesseract")

    if not extracted:
        extracted = _ocr_via_tesseract(path)
        if extracted:
            print(f"    [OCR] tesseract")

    if not extracted:
        print(f"    [OCR] текст не извлечён из {path.name}, пропускаю")
        return []

    chunks: list[Chunk] = []
    for piece in split_section(extracted):
        if len(piece.strip()) < MIN_CHUNK_CHARS:
            continue
        cid = _make_chunk_id(path.name, path.name, len(chunks))
        chunks.append(Chunk(
            chunk_id=cid, source=path.name, heading_path=path.stem,
            text=piece.strip(), char_count=len(piece.strip()), source_type="image",
        ))
    return chunks


# ── DISPATCHER ────────────────────────────────────────────────────────────────

def ingest_file(path: Path) -> list[Chunk]:
    ext = path.suffix.lower()
    if ext == ".docx":
        return ingest_docx(path)
    elif ext == ".pptx":
        return ingest_pptx(path)
    elif ext in IMAGE_EXTENSIONS:
        return ingest_image(path)
    else:
        print(f"[ingest] пропускаю неизвестный формат: {path.name}")
        return []


def ingest_directory(input_dir: Path) -> list[Chunk]:
    supported = {".docx", ".pptx"} | IMAGE_EXTENSIONS
    all_chunks: list[Chunk] = []
    for path in sorted(input_dir.iterdir()):
        if path.suffix.lower() in supported:
            print(f"  → {path.name} ({path.suffix})")
            all_chunks.extend(ingest_file(path))
    return all_chunks


if __name__ == "__main__":
    import sys
    input_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "input")
    out_path = Path(sys.argv[2] if len(sys.argv) > 2 else "output/chunks.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    chunks = ingest_directory(input_dir)
    out_path.write_text(
        json.dumps([asdict(c) for c in chunks], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    by_source: dict[str, int] = {}
    by_type: dict[str, int] = {}
    for c in chunks:
        by_source[c.source] = by_source.get(c.source, 0) + 1
        by_type[c.source_type] = by_type.get(c.source_type, 0) + 1

    print(f"\nЧанков: {len(chunks)} из {len(by_source)} файлов")
    for t, n in by_type.items():
        print(f"  {t}: {n} чанков")
    print(f"Сохранено в {out_path}")
