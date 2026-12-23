"""Document loaders for PDF, TXT, and Markdown files."""

from __future__ import annotations

from pathlib import Path

from rag.base import Document

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}
SUPPORTED_MIME_TYPES = [
    "application/pdf",
    "text/plain",
    "text/markdown",
]


class IngestionError(Exception):
    """User-safe error raised when an uploaded file cannot be parsed."""


def _read_text_file(path: Path) -> str:
    """Read a UTF-8 text/markdown file, falling back gracefully on Windows encodings."""
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1", errors="replace")


def _load_pdf(path: Path, source: str) -> list[Document]:
    """Extract text page-by-page from a PDF using `pypdf`."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise IngestionError(
            "PDF support requires `pypdf`. Install it with `pip install pypdf`."
        ) from exc

    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise IngestionError(f"Could not open PDF `{source}`: {exc}") from exc

    if reader.is_encrypted:
        raise IngestionError(f"PDF `{source}` is password-protected and cannot be read.")

    docs: list[Document] = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            docs.append(
                Document(
                    text=text,
                    source=source,
                    metadata={"page": page_num},
                )
            )

    if not docs:
        raise IngestionError(
            f"No selectable text was found in `{source}` (it may be a scanned/image PDF)."
        )
    return docs


def load_file(path: str | Path, original_name: str | None = None) -> list[Document]:
    """Load a PDF, TXT, or Markdown file into one or more raw `Document` objects."""
    file_path = Path(path)
    source = (original_name or file_path.name).strip() or file_path.name
    ext = Path(source).suffix.lower() or file_path.suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise IngestionError(
            f"Unsupported file type `{ext or 'unknown'}` for `{source}`. "
            f"Supported formats: {allowed}."
        )

    if not file_path.exists():
        raise IngestionError(f"Uploaded file `{source}` could not be found on disk.")

    if ext == ".pdf":
        return _load_pdf(file_path, source=source)

    text = _read_text_file(file_path).strip()
    if not text:
        raise IngestionError(f"File `{source}` is empty.")

    return [Document(text=text, source=source, metadata={})]
