import numpy as np
import pytest
from PIL import Image

from pilot.common import CONDITIONS, edit_seed, named_prompt
from pilot.count_animals import split_detections
from pilot.prepare_data import spread_over_locations, square_crop, usable
from pilot.report import hand_check, summarise

LABELLED = (100, 100, 300, 300)


def test_labelled_animal_and_its_parts_are_not_extra():
    boxes = [(105, 95, 305, 300), (120, 110, 180, 170), (50, 50, 450, 400)]
    extra, kept = split_detections(boxes, [0.9, 0.5, 0.4], LABELLED)
    assert extra == [] and kept


def test_separate_animal_counts_once():
    boxes = [(350, 100, 500, 300), (355, 105, 495, 295), (360, 110, 420, 180)]
    extra, kept = split_detections(boxes, [0.6, 0.8, 0.5], LABELLED)
    assert extra == [boxes[1]] and not kept


def test_specks_are_ignored():
    assert split_detections([(400, 400, 415, 415)], [0.9], LABELLED) == ([], False)


def test_crop_is_square_inside_frame_and_contains_animal():
    left, top, right, bottom = square_crop((1500, 700, 300, 200), 2048, 1494)
    assert right - left == pytest.approx(bottom - top)
    assert 0 <= left <= 1500 and right <= 2048 and right >= 1800
    assert top <= 700 and 900 <= bottom <= 1494 * 0.93 + 1e-6


@pytest.mark.parametrize("box", [(0, 500, 300, 200), (900, 1300, 300, 190), (300, 200, 1300, 1000)])
def test_cut_off_or_oversized_animals_are_dropped(box):
    assert square_crop(box, 2048, 1494) is None


def test_infrared_and_fogged_frames_are_dropped():
    noise = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    grey = np.repeat(noise[..., :1], 3, axis=2)
    assert not usable(Image.fromarray(grey))
    assert not usable(Image.fromarray(np.full((64, 64, 3), (120, 130, 150), dtype=np.uint8)))
    blocks = np.kron(noise[:8, :8], np.ones((16, 16, 1), dtype=np.uint8))
    assert usable(Image.fromarray(blocks))


def test_one_frame_per_sequence_and_locations_alternate():
    import random

    items = [({"seq_id": f"s{i // 2}", "location": "a" if i < 8 else "b"},) for i in range(12)]
    picked = [x[0] for x in spread_over_locations(items, random.Random(0))]
    assert len(picked) == 6
    assert {p["location"] for p in picked[:2]} == {"a", "b"}


def test_seed_is_stable_and_differs_between_scenes():
    assert edit_seed("x", "snow") == edit_seed("x", "snow") != edit_seed("x", "sunset")
    assert named_prompt("deer", "a snowy forest") == "a deer in a snowy forest"


def make_counts(extra_by_condition, n=20):
    return [
        {"image_id": str(i), "condition": c, "file": f"{c}/{i}", "extra": str(int(i < extra_by_condition[c])), "kept": "1"}
        for c in CONDITIONS for i in range(n)
    ]


def test_summary_rates_and_ratio():
    s = summarise(make_counts(dict(zip(CONDITIONS, (8, 2, 10, 4)))), n_boot=200)
    assert s["rates"] == dict(zip(CONDITIONS, (0.4, 0.1, 0.5, 0.2)))
    assert s["ratio"] == pytest.approx(0.4)
    lo, hi = s["intervals"]["inpaint_named"]
    assert lo < 0.4 < hi


def test_hand_check_judges_reject_with_human_labels():
    counts = make_counts(dict(zip(CONDITIONS, (2, 0, 0, 0))), n=4)
    key = [{"name": str(i), "file": f"inpaint_named/{i}"} for i in range(4)]
    # The detector flags 0 and 1. By eye, 0 and 2 have an extra animal and 3 was left blank.
    labels = [{"name": str(i), "extra_animals": v} for i, v in enumerate(("1", "0", "2", ""))]
    h = hand_check(labels, key, counts)
    assert h["n"] == 3
    assert h["precision"] == 0.5 and h["recall"] == 0.5
    assert h["reject"] == (1, 1)
    assert hand_check([{"name": "0", "extra_animals": ""}], key, counts) is None
