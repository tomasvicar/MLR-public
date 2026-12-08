"""Lab 12, Christmas trees: build the 64 x 64 training images (Open Images + Flickr photos).

Teacher-side script. It writes two files next to itself:

    trees64.npz              images  uint8 (N, 64, 64, 3); ids  the Open Images image id, or "flickr_<photo id>";
                             source  "openimages" or "flickr" for every image
    trees_credits.csv         one row per image: id, author, title, the photo's page, the licence, the box

The Open Images crops come first, in the order of their ids; the Flickr crops
follow. When trees64.npz already exists, the script asserts that its Open
Images part is reproduced bit for bit before it overwrites the file.

1. Open Images V7 (https://storage.googleapis.com/openimages/web/index.html),
training split, the bounding boxes of the class "Christmas tree" (/m/025nd).
Every one of these photos is CC BY 2.0 (asserted), so the crops may be
redistributed with attribution; the attribution is the credits file.
Selection (the "strict" filter):

- a box annotated as not truncated, not a group, not a depiction (a drawing)
  and not "inside" (shot from inside the object),
- at least 0.3 of the photo's height,
- one box per photo, the largest one.

The two annotation tables of Open Images are large (2.3 GB of boxes, 0.6 GB of
image metadata). The script streams them once and keeps only the rows it needs
in the ignored folder exercises/_datasety/ex12_trees/ (tree_boxes.csv,
meta.csv); later runs read those. The photos themselves are read from the
public bucket of the dataset and are not stored.

2. Flickr photos of the "christmas-trees" URL list of aleju/christmas-generator,
downloaded by exercises/_datasety/ex12_christmas/download.sh into the ignored
exercises/_datasety/ex12_christmas/raw/christmas-trees/. They carry NO licence
record (the author decided on 27 November 2026 to use them anyway, for more
training data); the credits file lists their URL and says so. They are whole
scenes, so the tree is located by an open-vocabulary detector (OWLv2), run once
by detect_flickr_trees.py; its boxes are the committed table
trees_flickr_boxes.csv, so this script needs no GPU and no detector. Selection:

- the detector's boxes with a score of at least FLICKR_MIN_SCORE,
- at least 0.3 of the photo's height,
- one box per photo, the largest one,
- no duplicate: not the same Flickr photo id as an Open Images photo or an
  earlier Flickr photo, and a correlation of at most DUPLICATE_CORR between
  the 32 x 32 crop and every Open Images crop and every kept Flickr crop.

Crop (both sources): a square around the box with the side 1.1 x the longer
side of the box, black where the square leaves the photo, resized to 64 x 64
(Lanczos).

    uv run python exercises/data/ex12/prepare_trees.py
"""

from __future__ import annotations

import concurrent.futures
import csv
import html
import io
import re
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "exercises" / "_datasety" / "ex12_trees"
OUT_IMAGES = Path(__file__).with_name("trees64.npz")
OUT_CREDITS = Path(__file__).with_name("trees_credits.csv")

LABEL = "/m/025nd"                      # Christmas tree
BOXES_URL = "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv"
META_URL = "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv"
PHOTO_URL = "https://s3.amazonaws.com/open-images-dataset/train/{}.jpg"
SIZE = 64
MARGIN = 1.1
MIN_HEIGHT = 0.3

FLICKR_PHOTOS = ROOT / "exercises" / "_datasety" / "ex12_christmas" / "raw" / "christmas-trees"
FLICKR_BOXES = Path(__file__).with_name("trees_flickr_boxes.csv")
FLICKR_MIN_SCORE = 0.4
FLICKR_LICENCE = "unknown: no licence record (Flickr photo from the URL list of aleju/christmas-generator)"
DUPLICATE_CORR = 0.95


def stream_rows(url: str, keep) -> list[list[str]]:
    """Read a large CSV from the web line by line and keep the rows for which keep(line) holds."""
    rows = []
    with urllib.request.urlopen(url) as response:
        text = io.TextIOWrapper(response, encoding="utf-8", newline="")
        next(text)                                             # header
        for line in text:
            if keep(line):
                rows.append(next(csv.reader([line])))
    return rows


def annotation_tables() -> tuple[list[list[str]], list[list[str]]]:
    """All Christmas-tree boxes and the metadata of their photos (cached, without headers)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    boxes_file, meta_file = CACHE / "tree_boxes.csv", CACHE / "meta.csv"
    if not boxes_file.exists():
        print("streaming the box annotations (2.3 GB) ...")
        rows = stream_rows(BOXES_URL, lambda line: LABEL in line)
        csv.writer(boxes_file.open("w", newline="", encoding="utf-8")).writerows(rows)
    boxes = list(csv.reader(boxes_file.open(encoding="utf-8")))
    if not meta_file.exists():
        print("streaming the image metadata (0.6 GB) ...")
        ids = {row[0] for row in boxes}
        rows = stream_rows(META_URL, lambda line: line[:16] in ids)
        csv.writer(meta_file.open("w", newline="", encoding="utf-8")).writerows(rows)
    meta = list(csv.reader(meta_file.open(encoding="utf-8")))
    return boxes, meta


def select(boxes: list[list[str]]) -> dict[str, tuple[float, float, float, float]]:
    """The strict filter: image id -> (xmin, xmax, ymin, ymax) of its largest accepted box."""
    # columns: ImageID, Source, LabelName, Confidence, XMin, XMax, YMin, YMax,
    #          IsOccluded, IsTruncated, IsGroupOf, IsDepiction, IsInside, ...
    best: dict[str, tuple[float, tuple[float, float, float, float]]] = {}
    for row in boxes:
        x0, x1, y0, y1 = (float(v) for v in row[4:8])
        if row[9:13] != ["0", "0", "0", "0"] or y1 - y0 < MIN_HEIGHT:
            continue
        area = (x1 - x0) * (y1 - y0)
        if row[0] not in best or area > best[row[0]][0]:
            best[row[0]] = (area, (x0, x1, y0, y1))
    return {image_id: box for image_id, (_, box) in sorted(best.items())}


def square_crop(photo: Image.Image, box: tuple[float, float, float, float]) -> np.ndarray:
    """A square of MARGIN x the longer side of the box around its centre, black outside the photo, SIZE x SIZE."""
    x0, x1, y0, y1 = box
    width, height = photo.size
    cx, cy = (x0 + x1) / 2 * width, (y0 + y1) / 2 * height
    side = max((x1 - x0) * width, (y1 - y0) * height) * MARGIN
    square = photo.crop((round(cx - side / 2), round(cy - side / 2), round(cx + side / 2), round(cy + side / 2)))
    return np.asarray(square.resize((SIZE, SIZE), Image.LANCZOS))


def crop(item: tuple[str, tuple[float, float, float, float]]) -> np.ndarray | None:
    image_id, box = item
    try:
        with urllib.request.urlopen(PHOTO_URL.format(image_id), timeout=30) as response:
            photo = Image.open(io.BytesIO(response.read())).convert("RGB")
    except Exception as error:                                 # a photo that disappeared is skipped
        print("skipped", image_id, error)
        return None
    return square_crop(photo, box)


def flickr_select() -> tuple[dict[str, tuple[str, float, tuple[float, float, float, float]]], dict[str, int]]:
    """The Flickr filter on the detector's table: file -> (url, score, box) and the counts of the rejected photos."""
    by_file: dict[str, list[dict[str, str]]] = {}
    for row in csv.DictReader(FLICKR_BOXES.open(encoding="utf-8")):
        by_file.setdefault(row["file"], []).append(row)
    selected, counts = {}, {"photos": len(by_file), "unreadable": 0, "no confident tree": 0, "too small": 0}
    for name, rows in sorted(by_file.items()):
        if rows[0]["status"] == "unreadable":
            counts["unreadable"] += 1
            continue
        confident = [r for r in rows if r["status"] == "ok" and float(r["score"]) >= FLICKR_MIN_SCORE]
        if not confident:
            counts["no confident tree"] += 1
            continue
        boxes = [(r, tuple(float(r[k]) for k in ("xmin", "xmax", "ymin", "ymax"))) for r in confident]
        boxes = [(r, b) for r, b in boxes if b[3] - b[2] >= MIN_HEIGHT]
        if not boxes:
            counts["too small"] += 1
            continue
        row, box = max(boxes, key=lambda rb: (rb[1][1] - rb[1][0]) * (rb[1][3] - rb[1][2]))
        selected[name] = (row["url"], float(row["score"]), box)
    return selected, counts


def flickr_crops(oi_images: np.ndarray, oi_flickr_ids: set[str]) -> tuple[list[tuple], np.ndarray, dict[str, int]]:
    """Crop the selected Flickr photos and drop the duplicates (of each other and of the Open Images photos)."""
    selected, counts = flickr_select()
    items, crops = [], []
    for name, (url, score, box) in selected.items():
        with Image.open(FLICKR_PHOTOS / name) as photo:
            crops.append(square_crop(photo.convert("RGB"), box))
        items.append((name, url, score, box))
    crops = np.stack(crops)

    # duplicates: the same Flickr photo id as an Open Images or an earlier photo, or a correlation of the
    # 32 x 32 crops above DUPLICATE_CORR with an Open Images crop or an earlier kept Flickr crop
    reference = signature(oi_images)
    own = signature(crops)
    keep, seen, n_dup = [], set(oi_flickr_ids), 0
    for i, (name, url, _, _) in enumerate(items):
        photo_id = re.search(r"/(\d+)_", url).group(1)
        corr = max((reference @ own[i]).max(), (own[keep] @ own[i]).max() if keep else -1.0)
        if photo_id in seen or corr > DUPLICATE_CORR:
            n_dup += 1
            continue
        seen.add(photo_id)
        keep.append(i)
    counts["duplicates"] = n_dup
    return [items[i] for i in keep], crops[keep], counts


def signature(images: np.ndarray) -> np.ndarray:
    """Every image as a 32 x 32 colour vector with zero mean and unit length (dot product = correlation)."""
    small = np.stack([np.asarray(Image.fromarray(im).resize((32, 32), Image.BILINEAR), float).ravel()
                      for im in images])
    small -= small.mean(1, keepdims=True)
    return small / np.linalg.norm(small, axis=1, keepdims=True)


def main() -> None:
    boxes, meta = annotation_tables()
    selected = select(boxes)
    print(f"{len(boxes)} boxes on {len({row[0] for row in boxes})} photos, {len(selected)} photos pass the filter")

    with concurrent.futures.ThreadPoolExecutor(32) as pool:
        crops = list(pool.map(crop, selected.items()))
    kept = [(image_id, image) for image_id, image in zip(selected, crops) if image is not None]
    oi_images = np.stack([image for _, image in kept])
    oi_ids = np.array([image_id for image_id, _ in kept])
    if OUT_IMAGES.exists():                                    # the Open Images part must not change
        with np.load(OUT_IMAGES) as previous:
            n = len(oi_ids)
            assert np.array_equal(previous["ids"][:n], oi_ids), "the Open Images ids changed"
            assert np.array_equal(previous["images"][:n], oi_images), "the Open Images crops changed"

    # columns of the metadata: ImageID, Subset, OriginalURL, OriginalLandingURL, License,
    #                          AuthorProfileURL, Author, Title, ...
    info = {row[0]: row for row in meta}
    oi_flickr_ids = {info[image_id][3].rstrip("/").split("/")[-1] for image_id in oi_ids}
    flickr, flickr_images, counts = flickr_crops(oi_images, oi_flickr_ids)
    flickr_ids = np.array(["flickr_" + re.search(r"/(\d+)_", url).group(1) for _, url, _, _ in flickr])
    print("Flickr photos:", counts, f"kept {len(flickr)}")

    images = np.concatenate([oi_images, flickr_images])
    ids = np.concatenate([oi_ids, flickr_ids])
    source = np.array(["openimages"] * len(oi_ids) + ["flickr"] * len(flickr_ids))
    assert len(set(ids)) == len(ids)
    np.savez_compressed(OUT_IMAGES, images=images, ids=ids, source=source)

    licences = set()
    with OUT_CREDITS.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["image_id", "author", "title", "source_url", "author_url", "licence",
                         "xmin", "xmax", "ymin", "ymax"])
        for image_id in oi_ids:
            row = info[image_id]
            licences.add(row[4])
            writer.writerow([image_id, html.unescape(row[6]), html.unescape(row[7]), row[3], row[5], row[4],
                             *selected[image_id]])
        for image_id, (_, url, _, box) in zip(flickr_ids, flickr):
            writer.writerow([image_id, "", "", url, "", FLICKR_LICENCE, *(f"{v:g}" for v in box)])
    assert licences == {"https://creativecommons.org/licenses/by/2.0/"}, licences
    print(f"{OUT_IMAGES.name}: {images.shape} {images.dtype}, {OUT_IMAGES.stat().st_size / 1e6:.1f} MB")
    print(f"{OUT_CREDITS.name}: {len(ids)} rows ({len(oi_ids)} Open Images, licences {licences}; "
          f"{len(flickr_ids)} Flickr, no licence record)")


if __name__ == "__main__":
    main()
