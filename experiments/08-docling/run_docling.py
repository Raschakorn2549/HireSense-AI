"""Experiment 08 — what Docling's layout model sees on each page: blocks, their kind and reading order.

Runs in an environment of its own (Docling is not a dependency of the project):
    python -m venv <somewhere> && <somewhere>/Scripts/python -m pip install docling
    <somewhere>/Scripts/python -I -X utf8 experiments/08-docling/run_docling.py <folder of PDFs> <out.json>

Text recognition is off: every PDF here has text. Everything runs on the CPU, because the language model needs the GPU.
"""

from __future__ import annotations

import json
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions  # noqa: E402
from docling.datamodel.base_models import InputFormat  # noqa: E402
from docling.datamodel.pipeline_options import PdfPipelineOptions  # noqa: E402
from docling.document_converter import DocumentConverter, PdfFormatOption  # noqa: E402
from docling_core.types.doc.document import ContentLayer  # noqa: E402


def main() -> int:
    options = PdfPipelineOptions(do_ocr=False, do_table_structure=False,
                                 accelerator_options=AcceleratorOptions(num_threads=8, device=AcceleratorDevice.CPU))
    reader = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    start = time.perf_counter()
    reader.initialize_pipeline(InputFormat.PDF)
    out = {"docling": version("docling"), "start_seconds": round(time.perf_counter() - start, 1), "files": {}}
    for path in sorted(Path(sys.argv[1]).glob("*.pdf")):
        start = time.perf_counter()
        doc = reader.convert(path).document
        items = []
        for item, _ in doc.iterate_items(included_content_layers=set(ContentLayer), with_groups=False):
            for prov in getattr(item, "prov", []):
                box = prov.bbox.to_bottom_left_origin(doc.pages[prov.page_no].size.height)
                items.append([prov.page_no, str(item.label.value), round(box.l, 1), round(box.r, 1), round(box.b, 1), round(box.t, 1)])
        out["files"][path.stem] = {"seconds": round(time.perf_counter() - start, 2), "blocks": items}
        print(path.stem, len(items), out["files"][path.stem]["seconds"], flush=True)
    Path(sys.argv[2]).write_text(json.dumps(out) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
