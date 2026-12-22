"""Native Chandra rendering plus local GGUF generation transport."""
from __future__ import annotations
import base64
import io
import json
import logging
import re
import subprocess
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from PIL import Image

LOG = logging.getLogger(__name__)


class NativePDF:
    def __init__(self, path):
        try:
            from importlib.metadata import version
            from chandra import load_file
            from chandra.prompts import OCR_LAYOUT_PROMPT
        except ImportError as exc:
            raise RuntimeError("Install chandra-ocr==0.3.0 (not the unrelated chandra package)") from exc
        if version("chandra-ocr") != "0.3.0":
            raise RuntimeError("This adapter requires chandra-ocr==0.3.0")
        # Chandra's PDF loader uses PDFium. Its public load_file returns rendered
        # images, not a page-count/scan-status API. Use the same underlying
        # library solely for document metadata, never rendering or OCR.
        import pypdfium2 as pdfium
        import pypdfium2.raw as raw
        self.path = Path(path)
        self.load_file = load_file
        self.prompt = OCR_LAYOUT_PROMPT
        self.raw = raw
        self.pdf = pdfium.PdfDocument(str(path))
        self.total = len(self.pdf)
        if self.total < 1:
            self.close()
            raise ValueError("PDF has no pages")

    def render(self, start, end):
        images = list(self.load_file(str(self.path), {"page_range": f"{start}-{end}"}))
        if len(images) != end - start + 1:
            raise RuntimeError("Native loader returned unexpected page count")
        return [image.convert("RGB") for image in images]

    def is_scan(self, physical):
        # Conservative image-only heuristic: a dominant raster object covering
        # >=90% of page and no text objects. Mixed/hidden-text scans are unknown.
        page = self.pdf[physical - 1]
        try:
            width, height = page.get_size()
            if width <= 0 or height <= 0:
                return False
            objects = list(page.get_objects())
            if any(obj.type == self.raw.FPDF_PAGEOBJ_TEXT for obj in objects):
                return False
            for obj in objects:
                if obj.type != self.raw.FPDF_PAGEOBJ_IMAGE:
                    continue
                x1, y1, x2, y2 = obj.get_bounds()
                area = max(0, min(width, x2) - max(0, x1)) * max(0, min(height, y2) - max(0, y1))
                if area >= 0.9 * width * height:
                    return True
            return False
        except (AttributeError, RuntimeError, ValueError) as exc:
            LOG.warning("Scan status unknown for page %s: %s", physical, exc)
            return False
        finally:
            page.close()

    def close(self):
        self.pdf.close()


def png_bytes(image: Image.Image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class GGUFBackend:
    """Exactly one HTTP generation call per uncached page; no automatic retry."""
    def __init__(self, url, model, max_tokens, timeout):
        self.url = url.rstrip("/")
        self.model = model
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def infer(self, image_bytes, prompt):
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," +
                    base64.b64encode(image_bytes).decode("ascii")}}
            ]}],
            "temperature": 0, "max_tokens": self.max_tokens,
        }
        request = urllib.request.Request(self.url + "/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
        with self.opener.open(request, timeout=self.timeout) as response:
            result = json.load(response)
        choice = result["choices"][0]
        content = choice["message"].get("content") or ""
        if isinstance(content, list):
            content = "".join(item.get("text", "") for item in content if isinstance(item, dict))
        content = re.sub(r"^\s*<think>.*?</think>\s*", "", content, flags=re.S)
        if choice.get("finish_reason") != "stop" or not content.strip():
            raise ValueError(f"Unsuccessful/truncated OCR: {choice.get('finish_reason')}")
        return {"raw": content, "finish_reason": choice["finish_reason"], "usage": result.get("usage", {})}


@contextmanager
def server(args, log_path):
    """Optionally start one owned llama-server for the entire invocation."""
    proc = None
    stream = None
    try:
        if args.server_exe:
            for path in (args.server_exe, args.gguf, args.mmproj):
                if not path or not Path(path).is_file():
                    raise FileNotFoundError(f"Missing server/model file: {path}")
            from urllib.parse import urlparse
            address = urlparse(args.url)
            if address.hostname not in ("127.0.0.1", "localhost") or not address.port:
                raise ValueError("Owned server requires a local URL with explicit port")
            command = [str(Path(args.server_exe).resolve()), "--host", "127.0.0.1",
                       "--port", str(address.port), "-m", str(Path(args.gguf).resolve()),
                       "--mmproj", str(Path(args.mmproj).resolve()), "-ngl", str(args.gpu_layers),
                       "-c", str(args.context_per_slot * args.workers), "--parallel", str(args.workers),
                       "--chat-template-kwargs", '{"enable_thinking":false}', "--no-webui",
                       "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
            stream = log_path.open("a", encoding="utf-8")
            proc = subprocess.Popen(command, cwd=str(Path(args.server_exe).resolve().parent),
                stdout=stream, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline = time.monotonic() + args.startup_timeout
        while time.monotonic() < deadline:
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(f"llama-server exited; see {log_path}")
            try:
                with opener.open(args.url.rstrip("/") + "/health", timeout=3) as response:
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(2)
        else:
            raise TimeoutError("Chandra server health timeout")
        yield GGUFBackend(args.url, args.model, args.max_tokens, args.timeout)
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if stream is not None:
            stream.close()

