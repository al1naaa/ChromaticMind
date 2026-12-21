"""Local scene analysis with the checkpoints selected in train.py."""
import argparse
import base64
import io
import json
import errno
import os
import threading
import tempfile
import shlex
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import quote

import torch
from PIL import Image, ImageOps

from model import ASSETS, CLASSES, Encoder, Head, features
from scene_model import MODEL_NAME, SceneEnsemble, full_view

ROOT = Path(__file__).resolve().parent
PAPER = ROOT.parent / "report/ChromaticMind_Paper.pdf"
MAX_BYTES = 12 * 1024**2


class Predictor:
    def __init__(self):
        torch.set_num_threads(4)
        self.encoder = Encoder()
        bundle = torch.load(ROOT / "results/Emotion6.pt", map_location="cpu", weights_only=True)
        self.mean, self.scale = bundle["mean"], bundle["scale"]
        self.winner = bundle["winner"]
        self.scene = SceneEnsemble(bundle)
        self.heads = {}
        for name, states in bundle["states"].items():
            if name == MODEL_NAME:
                continue
            head = Head(name)
            head.load_state_dict(states[0])
            self.heads[name] = head.eval()

    @torch.inference_mode()
    def predict(self,raw):
        original = self.one_view(raw)
        gray = self.one_view(raw, gray=True)
        original["gray"] = gray
        return original

    @torch.inference_mode()
    def one_view(self, raw, gray=False):
        with Image.open(io.BytesIO(raw)) as image:
            width, height = image.size
            if width * height > 24_000_000 or max(width, height) > 30 * min(width, height):
                raise ValueError("Choose an image under 24 megapixels with an aspect ratio up to 30:1.")
            image = ImageOps.exif_transpose(image).convert("RGB")
            if gray:
                image = image.convert("L").convert("RGB")
            color, crop = features(image)
            whole = full_view(image)
            image.thumbnail((240, 240))
            quantized = image.quantize(5, method=Image.Quantize.MEDIANCUT)
            swatches = quantized.getpalette()
            palette = [
                {"hex": "#%02x%02x%02x" % tuple(swatches[i * 3:i * 3 + 3]),
                 "share": count / (image.width * image.height)}
                for count, i in sorted(quantized.getcolors(), reverse=True)
            ]
        color = color[None]
        embedding = (self.encoder(crop[None]) - self.mean) / self.scale
        scores = {
            name: head(color, embedding).softmax(1)[0].tolist()
            for name, head in self.heads.items()
        }
        scores[MODEL_NAME] = self.scene(self.encoder, whole[None], color)[0].tolist()
        fuzzy = self.heads["Hybrid"].fuzzy
        _, weights = fuzzy(color)
        levels = ("low", "medium", "high")
        rules = [
            {"terms": [levels[i] for i in fuzzy.grid[index]], "weight": weights[0, index].item()}
            for index in weights[0].argsort(descending=True)[:3]
        ]
        return dict(classes=CLASSES, scores=scores, winner=self.winner, palette=palette,
                    features=color[0, :4].tolist(), rules=rules)


def analysis_handler(predictor):
    routes = {
        "/": (ROOT / "index.html", "text/html; charset=utf-8"),
        "/example.jpg": (ASSETS / "example.jpg", "image/jpeg"),
        "/film.jpg": (ROOT / "film_study/frames/bbb-455.jpg", "image/jpeg"),
        "/study": (PAPER, "application/pdf"),
    }

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, mime, body):
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path not in routes:
                return self.send_error(404)
            path, mime = routes[self.path]
            self.reply(200, mime, path.read_bytes())

        def do_POST(self):
            if self.path != "/analyze":
                return self.send_error(404)
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= MAX_BYTES:
                    raise ValueError("Choose a file between 1 byte and 12 MB.")
                result = predictor.predict(self.rfile.read(size))
            except (ValueError, OSError, Image.DecompressionBombError) as exc:
                message = "Cannot decode this image." if isinstance(exc, OSError) else str(exc)
                return self.reply(400, "application/json", json.dumps({"error": message}).encode())
            self.reply(200, "application/json", json.dumps(result).encode())

    return Handler


def save_analysis(raw, result, path):
    """Write a standalone view with real scores and an embedded display image."""
    with Image.open(io.BytesIO(raw)) as image:
        preview = ImageOps.exif_transpose(image).convert("RGB")
        preview.thumbnail((900, 900))
        output = io.BytesIO()
        preview.save(output, "JPEG", quality=86)
    payload = {"data": result, "photo": base64.b64encode(output.getvalue()).decode("ascii")}
    html = (ROOT / "index.html").read_text()
    script = '<script id="snapshot" type="application/json">' + json.dumps(payload) + '</script>'
    html = html.replace('<script id="app">', script + '\n<script id="app">')
    paper_url = quote(os.path.relpath(PAPER, path.resolve().parent))
    html = html.replace('href="/study"', 'href="' + paper_url + '"')
    path.write_text(html, encoding="utf-8")


def offline_session(predictor):
    """Serve a Mac with restricted local ports through interactive file reports."""
    folder = Path(tempfile.mkdtemp(prefix="chromaticmind-"))
    print("Offline image mode. Drag a photo from Finder into this window and press Return.")
    print("Press Return for the built-in example, or type q to quit.")
    while True:
        try:
            answer = input("Image: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if answer.lower() == "q":
            return
        try:
            if answer:
                path = Path(answer).expanduser()
                if not path.is_file():
                    parts = shlex.split(answer)
                    if len(parts) != 1:
                        raise ValueError("Choose one image at a time.")
                    path = Path(parts[0]).expanduser()
            else:
                path = ASSETS / "example.jpg"
            if path.stat().st_size > MAX_BYTES:
                raise ValueError("Choose a file under 12 MB.")
            raw = path.read_bytes()
            result = predictor.predict(raw)
            output = folder / f"{path.stem}-analysis.html"
            save_analysis(raw, result, output)
            print(output)
            webbrowser.open(output.as_uri())
        except (ValueError, OSError, Image.DecompressionBombError) as exc:
            print(f"Cannot analyze this image: {exc}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Print predictions for this image as JSON")
    parser.add_argument("--report", type=Path, help="Write an offline HTML analysis of --image")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--offline", action="store_true", help="Use local HTML files without a server")
    args = parser.parse_args()
    if args.report and not args.image:
        parser.error("--report requires --image")
    predictor = Predictor()
    if args.image:
        if args.image.stat().st_size > MAX_BYTES:
            parser.error("Choose a file under 12 MB.")
        raw = args.image.read_bytes()
        result = predictor.predict(raw)
        if args.report:
            save_analysis(raw, result, args.report)
            print(args.report.resolve())
        else:
            print(json.dumps(result, indent=2))
        return
    if args.offline:
        return offline_session(predictor)
    try:
        server = HTTPServer(("127.0.0.1", args.port), analysis_handler(predictor))
    except OSError as exc:
        if exc.errno not in (errno.EPERM, errno.EACCES):
            raise
        print("This environment restricts the local server port.")
        return offline_session(predictor)
    with server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print("Open", url, "  ·  Ctrl+C to stop", flush=True)
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
        server.serve_forever()


if __name__ == "__main__":
    main()
