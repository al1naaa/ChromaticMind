"""Export all 30 paired inferences for an offline browser. See SOURCES.md."""
from pathlib import Path
import base64, csv, io, json
from PIL import Image, ImageOps

root = Path(__file__).resolve().parent
frames = root / "film_study"
index = json.loads((frames / "manifest.json").read_text())
with (root / "results/film_pairs.csv").open() as f:
    rows = list(csv.DictReader(f))
classes = [key[6:] for key in rows[0] if key.startswith("color_")]
methods = list(dict.fromkeys(row["method"] for row in rows))
assert len(rows) == len(index)*len(methods) == 120
for item in index:
    photo = frames / item['file']
    item['rgb'] = base64.b64encode(photo.read_bytes()).decode()
    buffer = io.BytesIO()
    with Image.open(photo) as img:
        ImageOps.exif_transpose(img).convert("RGB").convert("L").save(buffer, "PNG")
    item['mono'] = base64.b64encode(buffer.getvalue()).decode()
    item['pairs'] = {}
    for row in rows:
        if row['frame'] == item['id']:
            pair = [[float(row[view+'_'+k]) for k in classes] for view in ('color','gray')]
            assert all(abs(sum(p)-1)<1e-5 for p in pair)
            item['pairs'][row['method']] = pair
    assert set(item['pairs']) == set(methods)
data = dict(frames=index, classes=classes, methods=methods)
template = (root / "demo_template.html").read_text()
(root.parent / "demo/Film_Demo.html").write_text(template.replace("%%DATA%%",json.dumps(data)))
