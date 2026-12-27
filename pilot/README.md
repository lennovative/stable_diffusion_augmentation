# Pilot: unlabelled animals in generated backgrounds

Diffusion background editing can paint a second animal into a photo. In a detection dataset that animal has no label. This pilot measures how often it happens and whether reconstruction attention reduces it.

50 daytime photos (deer, coyote, bobcat, dog, cat) from [Caltech Camera Traps](https://lila.science/datasets/caltech-camera-traps), four background prompts each.

| Condition | Method |
| --- | --- |
| `inpaint_named` | Stable Diffusion 1.5 inpainting, animal named in the prompt |
| `inpaint_unnamed` | the same, scene only |
| `step2_inversion` | latent transmission with the subject mask only |
| `step2_combined` | subject mask plus reconstruction attention |
| `reject` | `inpaint_named`, dropping images where the detector finds an extra animal |

The first four are generated (800 edits). `reject` is computed from the first.

## Run

From the repository root:

```bash
python -m pilot.prepare_data                 # about 1 minute, no GPU
python -m pilot.run_edits --limit 1          # trial run: 16 edits, check them by eye
python -m pilot.run_edits                    # the rest; can be stopped and restarted
python -m pilot.count_animals
python -m pilot.report
```

Then fill in `extra_animals` in `pilot_output/hand_check/labels.csv` (200 images, leave unclear ones blank) and run `pilot.report` again. Do not open `key.csv` first, as it reveals the conditions. The hand check shows how far the detector can be trusted, and it is the only fair way to judge `reject`, which uses the same detector to filter.

## Go / no-go

Continue with the paper if both hold:

- at least 10% of `inpaint_named` images contain an extra animal
- `step2_combined` has at most half the rate of `step2_inversion`

If `inpaint_unnamed` or `reject` does as well as `step2_combined`, the paper is a measurement study and step 2 is not its main result.

## Differences from the thesis setup

- All conditions share one SAM mask, prompted with the labelled box, instead of the attention mask. Only the editing method differs.
- Pass 2 (polishing) is off.
- `token_replace_frac` is 0, as in the thesis text. `config.ini` uses 0.2; pass `--token-replace-frac 0.2` with a new `--out` folder to compare.
- Other step 2 settings come from `[pass1]` in `config.ini`.
