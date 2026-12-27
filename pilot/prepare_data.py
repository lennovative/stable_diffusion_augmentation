"""
Select daytime Caltech Camera Traps images with one large animal, and save 512 px crops.

    python -m pilot.prepare_data --out pilot_data
"""

import argparse
import io
import json
import random
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from .common import SPECIES, format_box, write_csv

BASE_URL = "https://storage.googleapis.com/public-datasets-lila/"
LABELS_URL = BASE_URL + "caltechcameratraps/labels/caltech_bboxes_20200316.json"
IMAGES_URL = BASE_URL + "caltech-unzipped/cct_images/"

CROP_SCALE = 2.0        # crop side relative to the longer side of the animal box
STRIP_FRAC = 0.07       # camera text strips at the top and bottom of the frame
MIN_COLOUR = 6.0        # mean channel spread; infrared frames are close to 0
MAX_TINT = 1.6          # brightest over darkest channel mean; broken colour filters exceed this
MIN_CONTRAST = 28.0     # standard deviation of brightness; fogged lenses fall below this
EXCLUDED = Path(__file__).with_name("excluded.txt")     # image ids rejected by eye


def fetch(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def square_crop(box, width, height, scale=CROP_SCALE, strip=STRIP_FRAC):
    """Square crop around an xywh box, kept clear of the camera's text strips. None if it does not fit."""
    x, y, w, h = box
    first, last = height * strip, height * (1 - strip)
    side = min(max(w, h) * scale, width, last - first)
    # An animal cut off by the frame or filling the crop leaves too little background to edit.
    margin = 0.01
    if x < width * margin or x + w > width * (1 - margin) or y < first or y + h > last:
        return None
    if max(w, h) > side * 0.8:
        return None
    left = min(max(x + w / 2 - side / 2, 0), width - side)
    top = min(max(y + h / 2 - side / 2, first), last - side)
    return left, top, left + side, top + side


def candidates(labels, species, min_area, hours):
    """Images with exactly one boxed animal, of a wanted species, large enough and taken by day."""
    names = {c["id"]: c["name"] for c in labels["categories"]}
    per_image = defaultdict(list)
    for a in labels["annotations"]:
        per_image[a["image_id"]].append(a)

    out = defaultdict(list)
    for im in labels["images"]:
        anns = per_image.get(im["id"], [])
        if len(anns) != 1 or "bbox" not in anns[0]:
            continue
        name = names[anns[0]["category_id"]]
        if name not in species:
            continue
        x, y, w, h = anns[0]["bbox"]
        if w * h < min_area * im["width"] * im["height"]:
            continue
        try:
            hour = int(im["date_captured"][11:13])
        except (KeyError, ValueError):
            continue
        if not hours[0] <= hour < hours[1]:
            continue
        crop = square_crop((x, y, w, h), im["width"], im["height"])
        if crop:
            out[name].append((im, (x, y, w, h), crop))
    return out


def spread_over_locations(items, rng):
    """Shuffle, keep one frame per sequence, then alternate between camera locations."""
    items = list(items)
    rng.shuffle(items)
    by_location, seen = defaultdict(list), set()
    for item in items:
        im = item[0]
        if im["seq_id"] in seen:
            continue
        seen.add(im["seq_id"])
        by_location[im["location"]].append(item)
    queues = list(by_location.values())
    while queues:
        for q in queues:
            yield q.pop()
        queues = [q for q in queues if q]


def usable(image):
    """Reject infrared, strongly tinted, dark and fogged frames."""
    a = np.asarray(image.resize((128, 128)), dtype=np.float32)
    means = a.mean(axis=(0, 1))
    return bool(
        (a.max(axis=2) - a.min(axis=2)).mean() >= MIN_COLOUR
        and means.max() <= MAX_TINT * max(means.min(), 1)
        and a.mean(axis=2).std() >= MIN_CONTRAST
        and a.mean() >= 45
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="pilot_data")
    parser.add_argument("--per-species", type=int, default=10)
    parser.add_argument("--min-area", type=float, default=0.03, help="animal box area as a fraction of the frame")
    parser.add_argument("--hours", type=int, nargs=2, default=(8, 17))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    labels_path = out / "caltech_bboxes.json"
    if not labels_path.exists():
        print("Downloading labels (38 MB)")
        labels_path.write_bytes(fetch(LABELS_URL))
    labels = json.loads(labels_path.read_text())

    found = candidates(labels, SPECIES, args.min_area, args.hours)
    excluded = set(EXCLUDED.read_text().split())
    rows = []
    for species in SPECIES:
        kept = 0
        for im, box, crop in spread_over_locations(found[species], random.Random(args.seed)):
            if kept == args.per_species:
                break
            if im["id"] in excluded:
                continue
            image = Image.open(io.BytesIO(fetch(IMAGES_URL + im["file_name"]))).convert("RGB")
            # A few files are stored at another size than the labels state.
            sx, sy = image.width / im["width"], image.height / im["height"]
            image = image.crop((round(crop[0] * sx), round(crop[1] * sy), round(crop[2] * sx), round(crop[3] * sy)))
            if not usable(image):
                continue
            image.resize((512, 512), Image.Resampling.LANCZOS).save(out / "images" / f"{im['id']}.png")

            k = 512 / (crop[2] - crop[0])
            x, y, w, h = box
            local = ((x - crop[0]) * k, (y - crop[1]) * k, (x + w - crop[0]) * k, (y + h - crop[1]) * k)
            rows.append({"image_id": im["id"], "species": species, "location": im["location"], "box": format_box(local)})
            kept += 1
        print(f"{species}: {kept} images")
        if kept < args.per_species:
            print(f"[WARN] wanted {args.per_species} {species} images")

    write_csv(out / "manifest.csv", rows, ["image_id", "species", "location", "box"])
    print(f"{len(rows)} images from {len({r['location'] for r in rows})} locations -> {out / 'manifest.csv'}")


if __name__ == "__main__":
    main()
