"""Settings and small helpers shared by the pilot scripts."""

import csv
import zlib
from pathlib import Path

SPECIES = ("deer", "coyote", "bobcat", "dog", "cat")

# (short name, scene). The named prompt is "a <species> in <scene>", the unnamed one is just the scene.
SCENES = (
    ("snow", "a snowy forest"),
    ("sunset", "a dry grassland at sunset"),
    ("riverbank", "a muddy riverbank"),
    ("jungle", "a dense green jungle"),
)

CONDITIONS = (
    "inpaint_named",        # SD inpainting, animal named in the prompt
    "inpaint_unnamed",      # SD inpainting, scene only
    "step2_inversion",      # latent transmission with the subject mask only
    "step2_combined",       # subject mask plus reconstruction attention
)
# The fifth condition, "reject", reuses inpaint_named and is computed in report.py.


def named_prompt(species, scene):
    return f"a {species} in {scene}"


def edit_seed(image_id, scene_name):
    """Same seed for every condition, so conditions differ only in the method."""
    return zlib.crc32(f"{image_id}/{scene_name}".encode()) % (2**31)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_box(text):
    return tuple(float(v) for v in text.split())


def format_box(box):
    return " ".join(f"{v:.1f}" for v in box)
