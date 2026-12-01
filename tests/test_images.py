"""tests/test_images.py

PDF images: figures shown with the chapters on their page, and scanned pages transcribed by a
vision model (``ingestion/images.py``, ``ingestion/transcription.py``).
"""

from __future__ import annotations

import io
import json

import pytest

PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

from csr_lab.config import load_config  # noqa: E402
from csr_lab.ingestion.loader import load_document, processing_load_options  # noqa: E402
from csr_lab.llm.interface import GenerationRequest, GenerationResponse, LLMProvider, message_text  # noqa: E402
from csr_lab.llm.mock_provider import MockProvider  # noqa: E402
from csr_lab.pipelines.run import load_inputs, run_analysis  # noqa: E402


def jpeg(width: int, height: int, colour: str) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (width, height), colour).save(out, "JPEG")
    return out.getvalue()


def pdf_with_images(pages: list[tuple[list[str], list[bytes]]]) -> bytes:
    """A PDF whose pages have Helvetica text lines and JPEG images (drawn below the text)."""
    objects: list[bytes] = [b"<< /Type /Catalog /Pages 2 0 R >>", b"", b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    page_ids = []
    for lines, images in pages:
        image_ids = []
        for data in images:
            w, h = Image.open(io.BytesIO(data)).size
            objects.append(
                f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceRGB /BitsPerComponent 8 "
                f"/Filter /DCTDecode /Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream"
            )
            image_ids.append(len(objects))
        ops = ["BT", "/F1 10 Tf", "14 TL", "50 750 Td"]
        ops += [f"({line}) Tj" if j == 0 else f"T* ({line}) Tj" for j, line in enumerate(lines)]
        ops.append("ET")
        ops += [f"q 200 0 0 150 50 {400 - 160 * k} cm /Im{k} Do Q" for k in range(len(image_ids))]
        stream = "\n".join(ops).encode("latin-1")
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
        content = len(objects)
        xobjects = " ".join(f"/Im{k} {i} 0 R" for k, i in enumerate(image_ids))
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> "
            f"/XObject << {xobjects} >> >> /Contents {content} 0 R >>".encode()
        )
        page_ids.append(len(objects))
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(f'{p} 0 R' for p in page_ids)}] /Count {len(page_ids)} >>".encode()
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{off:010d} 00000 n \n".encode() for off in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


LOGO = jpeg(160, 160, "navy")  # on every page: page furniture
FIGURE = jpeg(320, 240, "red")
ICON = jpeg(24, 24, "green")  # too small


@pytest.fixture
def figure_pdf(tmp_path):
    pages = [
        (["Document ID: FIG-100", "Revision: A", "", "1 Scope", "1.1 This document applies to all suppliers."], [LOGO]),
        (["2 Marking", "2.1 Parts shall be marked as shown in the figure, according to HVG-QS-110."], [LOGO, FIGURE, ICON]),
        (["3 Records", "3.1 The supplier shall keep records for five years."], [LOGO]),
    ]
    path = tmp_path / "figures.pdf"
    path.write_bytes(pdf_with_images(pages))
    return path


def image_config(tmp_path, **images):
    return load_config(
        overrides={
            "llm": {"vision": True, "mock": {"reference_miss_rate": 0.0, "hallucination_rate": 0.0, "quote_paraphrase_rate": 0.0}},
            "processing": {"images": {"transcription_cache": str(tmp_path / "cache"), **images}},
        }
    )


class Recording(LLMProvider):
    """The mock model, remembering every request; ``transcripts``: page_transcription replies."""

    def __init__(self, config, transcripts: dict[int, str] | None = None):
        self.inner = MockProvider(config.llm.mock, model=config.llm.model)
        self.requests: list[GenerationRequest] = []
        self.transcripts = transcripts or {}

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.requests.append(request)
        if request.task == "page_transcription":
            page = json.loads(message_text(request.messages[-1]).split("<input_json>")[1].split("</input_json>")[0])["page"]
            return GenerationResponse(text=json.dumps({"text": self.transcripts.get(page, "")}))
        return self.inner.generate(request)

    def describe(self):
        return {"provider": "recording"}


def images_in(request: GenerationRequest) -> list[str]:
    content = next(m["content"] for m in request.messages if m["role"] == "user")
    return [p["image_url"]["url"] for p in content if isinstance(content, list) and p.get("type") == "image_url"]


def test_figures_are_listed_without_logos_and_icons(figure_pdf, tmp_path):
    config = image_config(tmp_path, chapter_figures=True)
    doc = load_document(figure_pdf, **processing_load_options(config.processing))
    assert doc.parse_status == "ok"
    assert [(i.page_number, i.width, i.height) for i in doc.images] == [(2, 320, 240)]
    assert any("printed on many pages" in w for w in doc.warnings)
    assert any("smaller than" in w for w in doc.warnings)
    assert "file_path" not in doc.model_dump()  # never stored with results


def test_figures_off_by_default(figure_pdf):
    assert load_document(figure_pdf).images == []


@pytest.mark.parametrize("strategy, task", [("single_pass", "single_pass_extraction"), ("staged", "reference_extraction")])
def test_chapter_is_sent_with_the_figure_on_its_page(figure_pdf, tmp_path, strategy, task):
    config = image_config(tmp_path, chapter_figures=True)
    docs, _ = load_inputs([figure_pdf], config)
    provider = Recording(config)
    result = run_analysis(docs, strategy=strategy, config=config, provider=provider)
    calls = [r for r in provider.requests if r.task == task]
    with_images = [r for r in calls if images_in(r)]
    assert len(with_images) == 1 and len(images_in(with_images[0])) == 1
    assert images_in(with_images[0])[0].startswith("data:image/jpeg;base64,")
    text = message_text(next(m for m in with_images[0].messages if m["role"] == "user"))
    payload = json.loads(text.split("<input_json>")[1].split("</input_json>")[0])
    units = payload.get("units") or payload.get("requirements")
    assert {u["chapter"]: u.get("figures") for u in units if "figures" in u} == {"2.1": ["FIG1"]}
    assert "FIG1: figure on page 2 of FIG-100" in [p.get("text") for p in with_images[0].messages[-1]["content"]]
    assert sorted(c.images for c in result.metadata.llm_calls if c.task == task) == sorted(len(images_in(r)) for r in calls)
    assert {r.chapter for r in result.requirements} == {"1.1", "2.1", "3.1"}  # the text analysis is unchanged


def test_no_figures_for_a_model_without_vision(figure_pdf, tmp_path):
    config = image_config(tmp_path, chapter_figures=True)
    config.llm.vision = False
    docs, _ = load_inputs([figure_pdf], config)
    provider = Recording(config)
    result = run_analysis(docs, strategy="single_pass", config=config, provider=provider)
    assert not any(images_in(r) for r in provider.requests)
    assert any("vision: true" in w for w in result.metadata.warnings)


@pytest.fixture
def scan_pdf(tmp_path):
    """Two scanned pages: images only, no text layer."""
    path = tmp_path / "scan.pdf"
    pages = [Image.new("RGB", (600, 800), "white"), Image.new("RGB", (600, 800), "white")]
    pages[0].save(path, "PDF", resolution=100, save_all=True, append_images=pages[1:])
    return path


SCAN_TEXT = {
    1: "Document ID: SCAN-7\nRevision: B\n\n1 Scope\n1.1 This document applies to all suppliers.",
    2: "2 Requirements\n2.1 The supplier shall comply with Specification HVG-QS-110.",
}


def test_scanned_pages_are_transcribed_and_cached(scan_pdf, tmp_path, monkeypatch):
    config = image_config(tmp_path, scanned_pages="transcribe")
    providers: list[Recording] = []

    def fake_provider(settings, run_seed=None):
        providers.append(Recording(config, SCAN_TEXT))
        return providers[-1]

    monkeypatch.setattr("csr_lab.llm.provider.create_provider", fake_provider)
    docs, _ = load_inputs([scan_pdf], config)
    doc = docs[0]
    assert doc.parse_status == "ok" and doc.transcribed_pages == [1, 2]
    assert (doc.canonical_identifier, doc.revision) == ("SCAN-7", "B")  # the header was read from the transcription
    assert "2.1 The supplier shall comply" in doc.text
    assert any("transcribed from the page image" in w for w in doc.warnings)
    sent = [r for r in providers[0].requests if r.task == "page_transcription"]
    assert len(sent) == 2 and all(len(images_in(r)) == 1 for r in sent)

    again, _ = load_inputs([scan_pdf], config)  # read back from the cache: no model call
    assert again[0].text == doc.text and not any(r.task == "page_transcription" for r in providers[1].requests)

    result = run_analysis(docs, strategy="staged", config=load_config(overrides={"llm": {"mock": {"reference_miss_rate": 0.0}}}))
    assert {r.chapter for r in result.requirements} == {"1.1", "2.1"}
    assert next(r for r in result.requirements if r.chapter == "2.1").referenced_document_ids == ["DOC-HVG-QS-110"]


def test_scans_stay_unsupported_without_a_vision_model(scan_pdf, tmp_path):
    config = image_config(tmp_path, scanned_pages="transcribe")
    config.llm.vision = False
    doc = load_inputs([scan_pdf], config)[0][0]
    assert doc.parse_status == "unsupported" and doc.transcribed_pages == []
    assert any("not marked `vision: true`" in w for w in doc.warnings)
