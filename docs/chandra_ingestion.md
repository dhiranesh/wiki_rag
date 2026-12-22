# Chandra-only hierarchical document extraction

Single Chandra OCR generation per uncached PDF page. The native layout HTML is
the sole source for OCR text, layout blocks, heading candidates and visual regions.
Python reconstructs the document-level TOC and generates synchronized outputs.

## Install (when ready)

From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r services/ocr/chandra/requirements.txt
```

The implementation targets the documented Chandra OCR 0.3.0 Python interface
(`chandra.load_file` and `chandra.prompts.OCR_LAYOUT_PROMPT`). The current project
environment did not have that package installed when this code was written.
The existing GGUF weights and projector are used through a llama.cpp server,
not through an additional model or the Hugging Face model loader.

## Execution (not run automatically)

Start your existing Chandra GGUF server separately with matching model and
projector, then run:

```powershell
.\.venv\Scripts\python.exe -m backend.ingestion.pipeline storage/documents --url http://127.0.0.1:9942 --model chandra-ocr-2 --model-revision abbe13142e5af96a4ebb65b609c510557c38d52f-Q4_K_M-mmproj-q8_0 --workers 3 --max-tokens 8192
```

Alternatively, let the CLI start and terminate exactly one server:

```powershell
$model = 'C:\Users\dhira\.cache\huggingface\hub\models--prithivMLmods--chandra-ocr-2-GGUF\snapshots\abbe13142e5af96a4ebb65b609c510557c38d52f\chandra-ocr-2.Q4_K_M.gguf'
$projector = Join-Path (Split-Path $model) 'chandra-ocr-2.mmproj-q8_0.gguf'
$server = Join-Path $env:TEMP 'chandra-llama-server-b13603\llama-server.exe'
.\.venv\Scripts\python.exe -m backend.ingestion.pipeline storage/documents --server-exe $server --gguf $model --mmproj $projector --model-revision abbe13142e5af96a4ebb65b609c510557c38d52f-Q4_K_M-mmproj-q8_0 --workers 3 --context-per-slot 16384 --max-tokens 8192
```

Use an available llama-server binary supporting these options. GPU memory may
require lowering workers or context; keep sufficient space for input and output.
The external server must serve only Chandra OCR 2 with its matching projector.
The CLI cannot independently authenticate the weights served by an external URL;
`--model-revision` is an operator-supplied identity.

## Output

```text
storage/artifacts/
  document_<full PDF SHA256>/
    document.hocr
    toc.md
    visual_index.md
    images/
      p000003_b0004.png
      p000008_scan.png
  pipeline.log
storage/checkpoints/
  document_<full PDF SHA256>/
    state.json
    p000001.png
    p000001.raw.json
    p000001.page.json
```

IDs are document-scoped; the full fingerprint identifies the document
globally. Identical PDF bytes intentionally share a document ID. Page numbers
are physical, one-based; the hOCR standard `ppageno` property is zero-based
and the explicit `data-page` attribute is physical and one-based.

## Architecture

1. Native Chandra `load_file` renders requested physical page ranges (one page
   at a time). Chandra's PDFium backend is used for page-count and scan metadata
   only, because the public loader returns image lists rather than metadata.
   PDFium is not used directly for rendering, OCR, text or layout extraction.
2. `services/ocr/chandra/client.py`: sends the official native layout prompt as one multimodal
   request per page; response length/empty output is treated as failure.
3. `backend/ingestion/extraction/layout.py`: validates native layout HTML; converts 0–1000 coordinates to
   original rendered pixels exactly once; retains block granularity and order.
   Raw HTML is saved unchanged in the response cache. Public hOCR sanitizes
   active markup and does not invent word/line boxes.
4. `backend/ingestion/extraction/toc.py`: maintains an active hierarchy and updates the same consolidated
   outline for each page; numbered headings, native heading tags, recognized
   chapters/appendices, repeated open headings, native margin labels, and
   separately recorded printed TOC evidence are supported.
5. `backend/ingestion/pipeline.py` and `backend/ingestion/checkpointing/store.py`: crops the exact page image sent to Chandra, publishes the
   three final files, caches successful responses, and verifies consistency.

## Recovery and boundaries

- Run the identical command again to resume. Successful raw responses are
  reused, including responses obtained in parallel beyond the last committed
  page. TOC changes are applied only in physical page order.
- The atomic checkpoint is the authoritative commit marker. Each output file
  is individually atomically replaced. The three files are not a single
  filesystem transaction; after an interrupted publication, resume to
  rebuild the projections. Readers should use a completed document only.
- Truncated, empty, rejected, or network-failed requests are not automatically
  retried. Network errors may leave uncertainty about whether the server
  generated a response. A later manual resume may issue a request for that
  failed page, never for a cached successful result.
- A malformed but server-successful native result is retained for inspection
  and causes processing to stop rather than fabricating layout. Correct the
  underlying model/transport configuration and use a fresh output root if a
  different extraction run is needed.
- Output files are rewritten from committed page records after each page.
  Rendered page memory is bounded by worker count; disk usage includes
  checkpoint images. Full output projection cost grows with document size.
- Printed TOC rows are evidence, not invented actual headings. Text matches
  resolve to observed physical headings; numeric-offset consensus can
  disambiguate repeated names. Ambiguous or missing matches remain unresolved.
- Hierarchy and duplicate detection are deterministic heuristics, not semantic
  guarantees. Number depth is preferred over inconsistent heading tags.
  A document excerpt may start at a deep level without invented ancestors.
  Heading recognition depends on Chandra's native labels. Printed TOC text
  not recognized by Chandra as such remains ordinary native content.
- Chart/map labels are used only when native output explicitly supplies them.
  Otherwise the generic native label is preserved. Table, figure, image and
  diagram blocks are cropped without inference. The scan heuristic only
  indexes a page-wide raster without PDF text objects; mixed pages and scans
  with hidden OCR text may not be identifiable. It is not a scan forensics tool.
- No TOC-conditioned model experiment is enabled: the native prompt and
  deterministic state updater avoid any extra generation call.

## Automated tests (offline)

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests/ingestion -v
```

Tests use synthetic native layout blocks, generated in-memory images and a
mock transport. They cover coordinate validation, native table preservation,
hierarchy, printed TOC separation, duplicate headings, resume, crop/index/hOCR
synchronization, and failed responses. No model/server/PDF is used in these tests.
Live API/GPU compatibility and OCR accuracy must be validated separately before
production use.

## Upstream documentation

- https://github.com/datalab-to/chandra
- https://github.com/datalab-to/chandra/blob/master/chandra/prompts.py
- https://pypi.org/project/chandra-ocr/0.3.0/

