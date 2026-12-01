"""src/csr_lab/ingestion/images.py

Images of PDF input: figures shown with their chapter, and page images of scans.

**Figures** (``processing.images.chapter_figures``). When a PDF is loaded, the images drawn on
its pages are listed as ``InputDocument.images`` (metadata only: page, size, hash). Left out:

* images smaller than ``min_pixels`` on either side (bullets, icons);
* images printed on at least ``repeated_min_share`` of the pages (logos in a running header),
  found the way ``loader.strip_running_lines`` finds running text: by identical content;
* images on transcribed pages (the scan itself; its text is already the page's text).

A chapter's figures are the images on the pages it spans (``page_start`` .. ``page_end``). A
page shared by two chapters gives its figures to both: the PDF does not say which of the two
a figure belongs to. Word documents and Excel workbooks have no pages: a figure belongs to the unit
whose text contains its ``[image]`` mark (``DocumentImage.offset``; ``docx.py``, ``xlsx.py``;
``list_docx_figures``). ``figures_for_units`` collects the figures of the units in one prompt, up
to ``max_per_call``, and labels them (``FIG1``, ``FIG2``, ...) so the prompt can say which unit
each one belongs to. The bytes are read from the file only then (``_file_images``, cached for
a few files), so a large library is never held in memory.

**Page images** (``render_page``) are what ``ingestion/transcription.py`` sends to the model
for a page without a text layer: a render of the page with PyMuPDF when it is installed, else
the largest image on the page (a scanned page is one big image).

Every image is scaled down to ``max_side`` and sent as JPEG (PNG when it has transparency).
Pillow is needed (``pip install pillow``); pypdf uses it to decode images.
"""

from __future__ import annotations

import base64
import hashlib
import io
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from csr_lab.config import ImageSettings
from csr_lab.schemas import DocumentImage, InputDocument

PILLOW_HINT = "PDF images need Pillow: `pip install pillow`"
ZIP_SUFFIXES = (".docx", ".xlsx", ".xlsm")  # Office files: images are zip members


class ImageSupportError(RuntimeError):
    pass


@dataclass(frozen=True)
class PromptImage:
    """An image ready to send: ``caption`` is the line of text shown just before it."""

    label: str
    caption: str
    mime: str
    data: bytes

    @property
    def data_url(self) -> str:
        return f"data:{self.mime};base64,{base64.b64encode(self.data).decode('ascii')}"


def _pil():
    try:
        from PIL import Image  # optional dependency
    except ImportError as exc:
        raise ImageSupportError(PILLOW_HINT) from exc
    return Image


def pillow_available() -> bool:
    try:
        _pil()
    except ImageSupportError:
        return False
    return True


def encode_for_model(data: bytes, max_side: int) -> tuple[str, bytes]:
    """(mime, bytes) of an image scaled to at most ``max_side`` pixels: JPEG, or PNG with transparency.
    A JPEG that is small enough is sent as it is."""
    image_mod = _pil()
    with image_mod.open(io.BytesIO(data)) as img:
        if img.format == "JPEG" and max(img.size) <= max_side and img.mode in ("RGB", "L"):
            return "image/jpeg", data
        img.load()
        if max(img.size) > max_side:
            img.thumbnail((max_side, max_side))
        out = io.BytesIO()
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            img.save(out, "PNG", optimize=True)
            return "image/png", out.getvalue()
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        img.save(out, "JPEG", quality=88)
        return "image/jpeg", out.getvalue()


# ---------------------------------------------------------------------------
# Reading images from a PDF
# ---------------------------------------------------------------------------


@dataclass
class _RawImage:
    page_number: int
    data: bytes
    width: int
    height: int
    sha256: str


def _page_images(path: Path) -> tuple[list[list[_RawImage]], int]:
    """Images per page (pypdf) and the number of images that could not be decoded."""
    _pil()
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages: list[list[_RawImage]] = []
    failed = 0
    for number, page in enumerate(reader.pages, start=1):
        found: list[_RawImage] = []
        try:
            files = list(page.images)
        except Exception:  # noqa: BLE001 - a damaged resource dictionary: no images on this page
            files, failed = [], failed + 1
        for f in files:
            try:
                data = f.data
                width, height = f.image.size
            except Exception:  # noqa: BLE001 - unsupported filters (JBIG2, ...) raise many types
                failed += 1
                continue
            found.append(_RawImage(number, data, width, height, hashlib.sha256(data).hexdigest()))
        pages.append(found)
    return pages, failed


@lru_cache(maxsize=4)
def _file_images(path: str, mtime: float) -> dict[str, bytes]:
    """Every image of a file (PDF or Word) by content hash (cached per file version)."""
    if Path(path).suffix.lower() in ZIP_SUFFIXES:
        from csr_lab.ingestion.docx import media_bytes

        return {hashlib.sha256(data).hexdigest(): data for data in media_bytes(path).values()}
    pages, _ = _page_images(Path(path))
    return {img.sha256: img.data for page in pages for img in page}


def list_docx_figures(
    path: Path, figures: list, settings: ImageSettings, groups: list[str] | None = None
) -> tuple[list[DocumentImage], list[str]]:
    """The figures of a Word document or Excel workbook (``docx.DocxFigure``: position and zip member),
    without small ones. ``groups`` (Excel: the sheet of each figure): an image in at least
    ``repeated_min_share`` of the groups (2 or more) is a logo and left out."""
    image_mod = _pil()
    from csr_lab.ingestion.docx import media_bytes

    data = media_bytes(path, sorted({f.part for f in figures}))
    sha = {part: hashlib.sha256(raw).hexdigest() for part, raw in data.items()}
    repeated: set[str] = set()  # by content: Excel often stores a logo once per sheet
    if groups:
        in_groups: dict[str, set[str]] = {}
        for fig, group in zip(figures, groups, strict=True):
            in_groups.setdefault(sha.get(fig.part, fig.part), set()).add(group)
        needed = max(2, int(settings.repeated_min_share * len(set(groups)) + 0.999))
        repeated = {key for key, found in in_groups.items() if len(found) >= needed}
    out: list[DocumentImage] = []
    small = unreadable = 0
    for n, fig in enumerate(figures, start=1):
        if sha.get(fig.part, fig.part) in repeated:
            continue
        raw = data.get(fig.part)
        try:
            with image_mod.open(io.BytesIO(raw)) as img:  # type: ignore[arg-type]
                width, height = img.size
                mime = "image/jpeg" if img.format == "JPEG" else "image/png"
        except Exception:  # noqa: BLE001 - EMF/WMF drawings and damaged files: left out
            unreadable += 1
            continue
        if min(width, height) < settings.min_pixels:
            small += 1
            continue
        out.append(DocumentImage(image_id=f"IMG-{n:03d}", offset=fig.offset, sha256=hashlib.sha256(raw).hexdigest(), width=width, height=height, mime=mime))  # type: ignore[arg-type]
    warnings = []
    if repeated:
        warnings.append(f"{len(repeated)} images repeated on many sheets (logos) are not shown to the model")
    if unreadable:
        warnings.append(f"{unreadable} images could not be read (e.g. EMF/WMF drawings) and are not shown to the model")
    if small:
        warnings.append(f"{small} images smaller than {settings.min_pixels} px are not shown to the model")
    return out, warnings


def image_bytes(file_path: str, sha256: str) -> bytes | None:
    path = Path(file_path)
    if not path.is_file():
        return None
    return _file_images(str(path), path.stat().st_mtime).get(sha256)


def list_figures(path: Path, settings: ImageSettings, *, skip_pages: Iterable[int] = ()) -> tuple[list[DocumentImage], list[str]]:
    """The figures of a PDF (see the module docstring) and warnings."""
    pages, failed = _page_images(path)
    warnings = [f"{failed} images could not be decoded and are not shown to the model"] if failed else []
    skip = set(skip_pages)
    on_pages: dict[str, set[int]] = {}
    for page in pages:
        for img in page:
            on_pages.setdefault(img.sha256, set()).add(img.page_number)
    needed = max(2, int(settings.repeated_min_share * len(pages) + 0.999))
    repeated = {sha for sha, found in on_pages.items() if len(pages) >= 2 and len(found) >= needed}
    small = 0
    figures: list[DocumentImage] = []
    for page in pages:
        seen: set[str] = set()
        for img in page:
            if img.page_number in skip or img.sha256 in repeated or img.sha256 in seen:
                continue
            seen.add(img.sha256)
            if min(img.width, img.height) < settings.min_pixels:
                small += 1
                continue
            figures.append(
                DocumentImage(
                    image_id=f"IMG-{img.page_number:03d}-{len(seen)}",
                    page_number=img.page_number,
                    sha256=img.sha256,
                    width=img.width,
                    height=img.height,
                    mime="image/jpeg" if img.data[:3] == b"\xff\xd8\xff" else "image/png",
                )
            )
    if repeated:
        warnings.append(f"{len(repeated)} images printed on many pages (logos) are not shown to the model")
    if small:
        warnings.append(f"{small} images smaller than {settings.min_pixels} px are not shown to the model")
    return figures, warnings


def render_page(path: Path, page_number: int, settings: ImageSettings) -> bytes | None:
    """An image of one page: rendered with PyMuPDF when installed, else the page's largest image."""
    try:
        import pymupdf as fitz  # type: ignore[import-not-found]
    except ImportError:
        try:
            import fitz  # type: ignore[import-not-found,no-redef]
        except ImportError:
            fitz = None  # type: ignore[assignment]
    if fitz is not None:
        with fitz.open(str(path)) as doc:
            return doc[page_number - 1].get_pixmap(dpi=settings.render_dpi).tobytes("png")
    pages, _ = _page_images(path)
    found = pages[page_number - 1] if 0 < page_number <= len(pages) else []
    if not found:
        return None
    return max(found, key=lambda i: i.width * i.height).data


# ---------------------------------------------------------------------------
# Figures for a prompt
# ---------------------------------------------------------------------------


def figures_enabled(config: Any) -> bool:
    """Chapter figures are on and the model can see them (``llm.vision``)."""
    return bool(config.processing.images.chapter_figures and config.llm.vision)


def unit_figures(ctx: Any, keyed: list[tuple[str, Any]]) -> tuple[dict[str, list[str]], list[PromptImage]]:
    """Figures for the requirements in one prompt (``keyed``: (key in the prompt, RequirementDraft))
    in a pipeline run (``ctx``: ``PipelineContext``); nothing unless ``figures_enabled``. Figures that
    were left out are noted in the run's warnings."""
    if not figures_enabled(ctx.config):
        return {}, []
    units = [FigureUnit(key, r.document_id, r.page_start, r.page_end, r.start_offset, r.end_offset, r.chapter) for key, r in keyed]
    labels, images, notes = figures_for_units(ctx.sources.documents, units, ctx.config.processing.images)
    for note in notes:
        ctx.recorder.warn(f"chapter figures: {note}")
    return labels, images


@dataclass(frozen=True)
class FigureUnit:
    """A unit in a prompt, as far as figures go: where it is in its document."""

    key: str
    document_id: str
    page_start: int | None = None
    page_end: int | None = None
    start_offset: int | None = None
    end_offset: int | None = None
    chapter: str | None = None

    def contains(self, fig: DocumentImage) -> bool:
        if fig.offset is not None:  # Word: by position in the text
            return self.start_offset is not None and self.end_offset is not None and self.start_offset <= fig.offset <= self.end_offset
        if fig.page_number is None or self.page_start is None:
            return False
        return self.page_start <= fig.page_number <= (self.page_end if self.page_end is not None else self.page_start)


def figures_for_units(
    documents: dict[str, InputDocument],
    units: list[FigureUnit],
    settings: ImageSettings,
) -> tuple[dict[str, list[str]], list[PromptImage], list[str]]:
    """The figures of the units in one prompt.

    Returns the figure labels per unit key, the images to send (at most ``max_per_call``; a
    figure on a page shared by two units is sent once) and notes (figures left out).
    """
    labels: dict[str, list[str]] = {}
    images: list[PromptImage] = []
    by_figure: dict[tuple[str, str], str] = {}  # (document, image id) -> label
    notes: list[str] = []
    left_out = 0
    for unit in units:
        key, doc_id = unit.key, unit.document_id
        doc = documents.get(doc_id)
        if doc is None or not doc.images or not doc.file_path:
            continue
        for fig in doc.images:
            if not unit.contains(fig):
                continue
            ref = (doc_id, fig.image_id)
            if ref not in by_figure:
                if len(images) >= settings.max_per_call:
                    left_out += 1
                    continue
                try:
                    data = image_bytes(doc.file_path, fig.sha256)
                    mime, data = encode_for_model(data, settings.max_side) if data else (None, None)
                except Exception as exc:  # noqa: BLE001 - a figure that cannot be read is left out, not fatal
                    notes.append(f"{doc_id} {fig.image_id}: could not be read ({str(exc)[:80]})")
                    continue
                if not data:
                    notes.append(f"{doc_id} {fig.image_id}: no longer in {Path(doc.file_path).name}")
                    continue
                label = f"FIG{len(images) + 1}"
                identifier = doc.canonical_identifier or doc_id
                where = f"on page {fig.page_number}" if fig.page_number is not None else f"in chapter {unit.chapter}" if unit.chapter else "in the text"
                images.append(PromptImage(label=label, caption=f"{label}: figure {where} of {identifier}", mime=mime, data=data))
                by_figure[ref] = label
            labels.setdefault(key, []).append(by_figure[ref])
    if left_out:
        notes.append(f"some prompts had more figures than max_per_call={settings.max_per_call}; the rest were not sent")
    return labels, images, notes
