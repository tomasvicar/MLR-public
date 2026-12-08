"""Lab 12, Christmas trees: find the tree in the Flickr photos (writes trees_flickr_boxes.csv).

Teacher-side script, run once on a GPU machine; prepare_trees.py then reads the
committed table and needs no detector.

The photos are the "christmas-trees" URL list of aleju/christmas-generator
(https://github.com/aleju/christmas-generator), downloaded by
exercises/_datasety/ex12_christmas/download.sh into the ignored
exercises/_datasety/ex12_christmas/raw/christmas-trees/ (one file per URL, the
URL without the scheme and with "/" replaced by "-"). They are whole scenes
(rooms, squares) with no annotations and no licence record.

Detector: OWLv2 (google/owlv2-base-patch16-ensemble, open-vocabulary), text
query "a photo of a christmas tree". For every photo the table keeps up to
MAX_BOXES boxes with a score of at least MIN_SCORE (after non-maximum
suppression), as fractions of the photo's width and height like the Open
Images boxes. A photo with no such box gets one row with an empty box, an
unreadable photo one row with the status "unreadable". The thresholds that
decide which box is used are applied later, in prepare_trees.py.

    uv run --with torch --with transformers python exercises/data/ex12/detect_flickr_trees.py [photo_dir] [url_list] [out_csv]

(It was run on 27 November 2026 on an RTX 4070 Ti SUPER with torch 2.15 and
transformers 5.24 in 6 minutes.)
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import Owlv2ForObjectDetection, Owlv2Processor

ROOT = Path(__file__).resolve().parents[3]
PHOTOS = ROOT / "exercises" / "_datasety" / "ex12_christmas" / "raw" / "christmas-trees"
URLS = ROOT / "exercises" / "_datasety" / "ex12_christmas" / "urls" / "christmas-trees_urls.txt"
OUT = Path(__file__).with_name("trees_flickr_boxes.csv")

MODEL = "google/owlv2-base-patch16-ensemble"
QUERY = "a photo of a christmas tree"
MIN_SCORE = 0.2
MAX_BOXES = 5
NMS_IOU = 0.5


def file_name(url: str) -> str:
    return url.split("://", 1)[1].replace("/", "-")


def main() -> None:
    photos = Path(sys.argv[1]) if len(sys.argv) > 1 else PHOTOS
    urls_file = Path(sys.argv[2]) if len(sys.argv) > 2 else URLS
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else OUT
    urls = {file_name(u): u for u in (line.strip() for line in urls_file.open(encoding="utf-8")) if "://" in u}
    files = sorted(p for p in photos.iterdir() if p.name in urls)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = Owlv2Processor.from_pretrained(MODEL)
    model = Owlv2ForObjectDetection.from_pretrained(MODEL).to(device).eval()

    rows = []
    for i, path in enumerate(files):
        url = urls[path.name]
        try:
            photo = Image.open(path)
            photo.load()
            photo = photo.convert("RGB")
        except Exception:
            rows.append([path.name, url, "", "", "unreadable", "", "", "", "", ""])
            continue
        width, height = photo.size
        inputs = processor(text=[[QUERY]], images=photo, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        side = max(width, height)                  # OWLv2 pads the photo to a square at the bottom right
        result = processor.image_processor.post_process_object_detection(
            outputs, threshold=MIN_SCORE, target_sizes=torch.tensor([[side, side]], device=device))[0]
        boxes, scores = result["boxes"], result["scores"]
        keep = _nms(boxes, scores)
        found = 0
        for k in keep[:MAX_BOXES]:
            x0, y0, x1, y1 = boxes[k].tolist()
            x0, x1 = max(x0, 0) / width, min(x1, width) / width
            y0, y1 = max(y0, 0) / height, min(y1, height) / height
            rows.append([path.name, url, width, height, "ok", f"{scores[k].item():.4f}",
                         f"{x0:.6f}", f"{x1:.6f}", f"{y0:.6f}", f"{y1:.6f}"])
            found += 1
        if not found:
            rows.append([path.name, url, width, height, "no_box", "", "", "", "", ""])
        if i % 200 == 0:
            print(i, len(files), flush=True)

    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["file", "url", "width", "height", "status", "score", "xmin", "xmax", "ymin", "ymax"])
        writer.writerows(rows)
    print(f"{out}: {len(rows)} rows for {len(files)} photos")


def _nms(boxes: torch.Tensor, scores: torch.Tensor) -> list[int]:
    """Greedy non-maximum suppression, highest score first (indices into boxes)."""
    order = scores.argsort(descending=True).tolist()
    keep: list[int] = []
    for i in order:
        b = boxes[i]
        ok = True
        for j in keep:
            c = boxes[j]
            w = (torch.minimum(b[2], c[2]) - torch.maximum(b[0], c[0])).clamp(min=0)
            h = (torch.minimum(b[3], c[3]) - torch.maximum(b[1], c[1])).clamp(min=0)
            inter = w * h
            union = (b[2] - b[0]) * (b[3] - b[1]) + (c[2] - c[0]) * (c[3] - c[1]) - inter
            if inter / union > NMS_IOU:
                ok = False
                break
        if ok:
            keep.append(i)
    return keep


if __name__ == "__main__":
    main()
