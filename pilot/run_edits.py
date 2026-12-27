"""
Replace the background of every pilot image under each condition. Finished images are skipped.

    python -m pilot.run_edits --data pilot_data --out pilot_output

Every condition gets the same SAM subject mask, prompted with the labelled box, so
differences come from the editing method and not from the mask.
"""

import argparse
import configparser
import gc
import time
from pathlib import Path

import torch
from PIL import Image

from .common import CONDITIONS, SCENES, edit_seed, named_prompt, parse_box, read_csv, write_csv

EDIT_FIELDS = ["image_id", "species", "scene", "condition", "prompt", "seconds", "file"]


def subject_masks(rows, data_dir, out_dir, model_id, device):
    """One 512 px mask per image, saved as PNG so that it can be checked by eye."""
    todo = [r for r in rows if not (out_dir / f"{r['image_id']}.png").exists()]
    if not todo:
        return
    from transformers import SamModel, SamProcessor

    out_dir.mkdir(parents=True, exist_ok=True)
    model = SamModel.from_pretrained(model_id).to(device).eval()
    processor = SamProcessor.from_pretrained(model_id)
    for r in todo:
        image = Image.open(data_dir / "images" / f"{r['image_id']}.png").convert("RGB")
        inputs = processor(images=image, input_boxes=[[list(parse_box(r["box"]))]], return_tensors="pt").to(device)
        with torch.no_grad():
            pred = model(**inputs)
        masks = processor.post_process_masks(
            pred.pred_masks.cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu()
        )[0][0]
        best = masks[int(pred.iou_scores[0, 0].argmax())]
        Image.fromarray((best.numpy() * 255).astype("uint8")).save(out_dir / f"{r['image_id']}.png")
    del model
    gc.collect()
    torch.cuda.empty_cache()


def load_mask(path, size):
    """Binary subject mask [1,1,size,size]. Any overlap with the subject counts as subject."""
    import numpy as np

    mask = torch.from_numpy(np.asarray(Image.open(path).convert("L")).copy()).float()[None, None] / 255
    return (torch.nn.functional.adaptive_max_pool2d(mask, size) > 0.5).float()


class Log:
    def __init__(self, path):
        self.path = path
        self.rows = read_csv(path) if path.exists() else []
        self.done = {(r["image_id"], r["scene"], r["condition"]) for r in self.rows}

    def add(self, **row):
        self.rows.append(row)
        self.done.add((row["image_id"], row["scene"], row["condition"]))
        write_csv(self.path, self.rows, EDIT_FIELDS)


def pending(rows, conditions, log):
    for r in rows:
        jobs = [
            (name, scene, c)
            for name, scene in SCENES
            for c in conditions
            if (r["image_id"], name, c) not in log.done
        ]
        if jobs:
            yield r, jobs


def save_edit(image, out, log, r, scene_name, condition, prompt, seconds):
    file = Path("edits") / condition / f"{r['image_id']}__{scene_name}.png"
    (out / file).parent.mkdir(parents=True, exist_ok=True)
    image.save(out / file)
    log.add(image_id=r["image_id"], species=r["species"], scene=scene_name, condition=condition,
            prompt=prompt, seconds=f"{seconds:.1f}", file=file.as_posix())
    print(f"{condition:16s} {r['species']:8s} {scene_name:10s} {seconds:6.1f}s", flush=True)


def run_inpainting(rows, conditions, data, out, log, args):
    work = list(pending(rows, conditions, log))
    if not work:
        return
    from diffusers import DDIMScheduler, StableDiffusionInpaintPipeline

    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        args.inpaint_model, safety_checker=None, torch_dtype=args.dtype
    ).to(args.device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.enable_attention_slicing()
    pipe.set_progress_bar_config(disable=True)

    for r, jobs in work:
        image = Image.open(data / "images" / f"{r['image_id']}.png").convert("RGB")
        keep = load_mask(out / "masks" / f"{r['image_id']}.png", 512)[0, 0]
        repaint = Image.fromarray(((1 - keep).numpy() * 255).astype("uint8"))
        for scene_name, scene, condition in jobs:
            prompt = named_prompt(r["species"], scene) if condition == "inpaint_named" else scene
            start = time.time()
            edited = pipe(
                prompt=prompt, image=image, mask_image=repaint, height=512, width=512,
                num_inference_steps=args.steps, guidance_scale=7.5, strength=1.0,
                generator=torch.Generator("cpu").manual_seed(edit_seed(r["image_id"], scene_name)),
            ).images[0]
            save_edit(edited, out, log, r, scene_name, condition, prompt, time.time() - start)
    del pipe
    gc.collect()
    torch.cuda.empty_cache()


def run_step2(rows, conditions, data, out, log, args):
    work = list(pending(rows, conditions, log))
    if not work:
        return
    from sd_editing import load_sd15_edit_pipe
    from sd_editing.editing import reconstruct_ddim_with_attention_restoration
    from sd_editing.inversion import ddim_invert_store

    cfg = configparser.ConfigParser()
    cfg.read(args.config)
    g, p1 = cfg["generation"], cfg["pass1"]
    places = tuple(p.strip() for p in g["allowed_places"].split(","))

    pipe, _ = load_sd15_edit_pipe(args.sd_model, device=args.device, dtype=args.dtype)

    for r, jobs in work:
        image = Image.open(data / "images" / f"{r['image_id']}.png").convert("RGB")
        mask = load_mask(out / "masks" / f"{r['image_id']}.png", 64)
        start = time.time()
        inv = ddim_invert_store(
            pipe, image=image, prompt=f"a {r['species']}", num_inference_steps=args.steps,
            invert_frac=p1.getfloat("invert_frac"), guidance_scale=p1.getfloat("inversion_guidance_scale"),
            capture_attention=False,
        )
        # The inversion is shared, so its cost is split over the edits that use it.
        share = (time.time() - start) / len(jobs)
        for scene_name, scene, condition in jobs:
            prompt = named_prompt(r["species"], scene)
            torch.manual_seed(edit_seed(r["image_id"], scene_name))
            start = time.time()
            edited = reconstruct_ddim_with_attention_restoration(
                pipe, latents_all=inv["latents_all"], attns_all=inv["attns_all"],
                prompt=prompt, tokens=[r["species"]], external_mask=mask,
                use_inversion_attention_transmission=True,
                use_reconstruction_attention_transmission=condition == "step2_combined",
                num_inference_steps=args.steps,
                attention_res=g.getint("attention_res"), allowed_places=places,
                guidance_scale=p1.getfloat("guidance_scale"), eta=p1.getfloat("eta"),
                transmission_alpha=p1.getfloat("transmission_alpha"),
                transmission_alpha_end=p1.getfloat("transmission_alpha_end"),
                initial_noise_beta=p1.getfloat("initial_noise_beta"),
                recon_dilate_radius=p1.getint("recon_dilate_radius"),
                transition_gap_radius=p1.getint("transition_gap_radius"),
                alpha_decay_start=p1.getfloat("alpha_decay_start"),
                recon_alpha_decay=p1.getboolean("recon_alpha_decay"),
                recon_attn_start_frac=p1.getfloat("recon_attn_start_frac"),
                token_replace_frac=args.token_replace_frac,
                token_replace_generic=p1["token_replace_generic"],
            )
            save_edit(edited, out, log, r, scene_name, condition, prompt, time.time() - start + share)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="pilot_data")
    parser.add_argument("--out", default="pilot_output")
    parser.add_argument("--config", default="config.ini", help="step 2 settings are read from [pass1]")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument("--limit", type=int, help="only the first N images, for a trial run")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--token-replace-frac", type=float, default=0.0,
                        help="config.ini uses 0.2; 0 matches the method as the thesis describes it")
    parser.add_argument("--sd-model", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    parser.add_argument("--inpaint-model", default="stable-diffusion-v1-5/stable-diffusion-inpainting")
    parser.add_argument("--sam-model", default="facebook/sam-vit-base")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.dtype = torch.float16 if args.device.startswith("cuda") else torch.float32

    data, out = Path(args.data), Path(args.out)
    rows = read_csv(data / "manifest.csv")[: args.limit]
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "edits.csv")

    subject_masks(rows, data, out / "masks", args.sam_model, args.device)
    run_inpainting(rows, [c for c in args.conditions if c.startswith("inpaint")], data, out, log, args)
    run_step2(rows, [c for c in args.conditions if c.startswith("step2")], data, out, log, args)
    print(f"{len(log.rows)} edits listed in {out / 'edits.csv'}")


if __name__ == "__main__":
    main()
