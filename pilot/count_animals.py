"""
Count animals outside the labelled one, and write a blinded sheet for checking by hand.

    python -m pilot.count_animals --data pilot_data --out pilot_output
"""

import argparse
import random
import shutil
from pathlib import Path

import torch
from PIL import Image

from .common import CONDITIONS, format_box, parse_box, read_csv, write_csv

COUNT_FIELDS = ["file", "image_id", "species", "scene", "condition", "extra", "kept", "extra_boxes"]


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def overlap(a, b):
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def iou(a, b):
    inter = overlap(a, b)
    return inter / (area(a) + area(b) - inter + 1e-9)


def split_detections(boxes, scores, labelled, min_area=0.002 * 512 * 512):
    """
    Return (extra boxes, whether the labelled animal was found).

    A box mostly inside the labelled box is a part of that animal. A box that covers it is
    the same animal, or a group; neither counts as extra, so the count is conservative.
    """
    order = sorted(range(len(boxes)), key=lambda i: -scores[i])
    extra, kept = [], False
    for i in order:
        b = boxes[i]
        if area(b) < min_area:
            continue
        inter = overlap(b, labelled)
        if inter > 0.5 * area(b) or inter > 0.5 * area(labelled):
            kept = kept or iou(b, labelled) > 0.4
            continue
        if all(iou(b, e) < 0.5 and overlap(b, e) < 0.7 * min(area(b), area(e)) for e in extra):
            extra.append(b)
    return extra, kept


class Detector:
    def __init__(self, model_id, device, threshold):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device).eval()
        self.device, self.threshold = device, threshold

    def __call__(self, image, species):
        inputs = self.processor(images=image, text=f"{species}. animal.", return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model(**inputs)
        res = self.processor.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=self.threshold, text_threshold=0.25, target_sizes=[image.size[::-1]]
        )[0]
        return res["boxes"].cpu().tolist(), res["scores"].cpu().tolist()


def write_hand_check(rows, out, per_condition, seed):
    """Copy a random sample under neutral names. key.csv holds the conditions; do not open it first."""
    folder = out / "hand_check"
    if (folder / "labels.csv").exists():
        print(f"{folder / 'labels.csv'} exists, sample left unchanged")
        return
    rng = random.Random(seed)
    sample = []
    for c in CONDITIONS:
        group = [r for r in rows if r["condition"] == c]
        sample += rng.sample(group, min(per_condition, len(group)))
    rng.shuffle(sample)
    (folder / "images").mkdir(parents=True, exist_ok=True)
    labels, key = [], []
    for i, r in enumerate(sample):
        name = f"{i:03d}.png"
        shutil.copy(out / r["file"], folder / "images" / name)
        labels.append({"name": name, "species": r["species"], "extra_animals": ""})
        key.append({"name": name, "file": r["file"]})
    write_csv(folder / "labels.csv", labels, ["name", "species", "extra_animals"])
    write_csv(folder / "key.csv", key, ["name", "file"])
    print(f"Fill in extra_animals for {len(sample)} images in {folder / 'labels.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="pilot_data")
    parser.add_argument("--out", default="pilot_output")
    parser.add_argument("--model", default="IDEA-Research/grounding-dino-tiny")
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--hand-check", type=int, default=50, help="images per condition to check by hand")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    data, out = Path(args.data), Path(args.out)
    detect = Detector(args.model, args.device, args.threshold)
    manifest = {r["image_id"]: r for r in read_csv(data / "manifest.csv")}

    def count(path, m):
        boxes, scores = detect(Image.open(path).convert("RGB"), m["species"])
        extra, kept = split_detections(boxes, scores, parse_box(m["box"]))
        return {"extra": len(extra), "kept": int(kept), "extra_boxes": ";".join(format_box(b) for b in extra)}

    edits = read_csv(out / "edits.csv")
    rows = []
    # The unedited crops show how often the detector reports an extra animal where there is none.
    for image_id in sorted({e["image_id"] for e in edits}):
        m = manifest[image_id]
        rows.append({"file": "", "image_id": image_id, "species": m["species"], "scene": "", "condition": "original",
                     **count(data / "images" / f"{image_id}.png", m)})
    for e in edits:
        rows.append({k: e[k] for k in ("file", "image_id", "species", "scene", "condition")}
                    | count(out / e["file"], manifest[e["image_id"]]))

    write_csv(out / "counts.csv", rows, COUNT_FIELDS)
    print(f"{len(rows)} images counted -> {out / 'counts.csv'}")
    write_hand_check([r for r in rows if r["file"]], out, args.hand_check, args.seed)


if __name__ == "__main__":
    main()
