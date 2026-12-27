"""Runs the edit loop on a tiny, randomly initialised Stable Diffusion. Checks wiring, not quality."""

import json

import pytest
import torch
from diffusers import AutoencoderKL, DDIMInverseScheduler, DDIMScheduler, StableDiffusionImg2ImgPipeline, UNet2DConditionModel
from PIL import Image
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

from sd_editing.editing import reconstruct_ddim_with_attention_restoration
from sd_editing.inversion import ddim_invert_store


@pytest.fixture(scope="module")
def pipe(tmp_path_factory):
    folder = tmp_path_factory.mktemp("tokenizer")
    words = ["a", "deer", "in", "snow"]
    letters = sorted(set("".join(words)))
    vocab = letters + [c + "</w>" for c in letters]
    merges = []
    for w in words[1:]:
        parts = list(w[:-1]) + [w[-1] + "</w>"]
        while len(parts) > 1:
            pair = (parts[0], parts[1])
            if pair not in merges:
                merges.append(pair)
            parts = ["".join(pair)] + parts[2:]
            if parts[0] not in vocab:
                vocab.append(parts[0])
    vocab += ["<|startoftext|>", "<|endoftext|>"]
    (folder / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(vocab)}))
    (folder / "merges.txt").write_text("#version: 0.2\n" + "\n".join(" ".join(m) for m in merges) + "\n")
    tokenizer = CLIPTokenizer(str(folder / "vocab.json"), str(folder / "merges.txt"), model_max_length=77)

    torch.manual_seed(0)
    text = CLIPTextModel(CLIPTextConfig(
        vocab_size=len(vocab), hidden_size=32, intermediate_size=37, num_hidden_layers=2, num_attention_heads=4,
        bos_token_id=len(vocab) - 2, eos_token_id=len(vocab) - 1, pad_token_id=len(vocab) - 1,
    ))
    unet = UNet2DConditionModel(
        block_out_channels=(32, 64), layers_per_block=1, sample_size=64, in_channels=4, out_channels=4,
        down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"), up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
        cross_attention_dim=32, attention_head_dim=8,
    )
    vae = AutoencoderKL(
        block_out_channels=(8, 8, 8, 8), down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4, latent_channels=4, norm_num_groups=4,
    )
    scheduler = DDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", clip_sample=False, set_alpha_to_one=False, steps_offset=1)
    p = StableDiffusionImg2ImgPipeline(vae, text.eval(), tokenizer, unet.eval(), scheduler, None, None, requires_safety_checker=False)
    p.inverse_scheduler = DDIMInverseScheduler.from_config(scheduler.config)
    p.set_progress_bar_config(disable=True)
    return p


def edit(pipe, inv, combined, mask):
    torch.manual_seed(1)
    return reconstruct_ddim_with_attention_restoration(
        pipe, latents_all=inv["latents_all"], attns_all=inv["attns_all"], prompt="a deer in snow", tokens=["deer"],
        external_mask=mask, num_inference_steps=4, allowed_places=("up", "down"),
        use_reconstruction_attention_transmission=combined, transmission_alpha_end=1.0,
    )


def test_external_mask_works_without_inversion_attention(pipe, monkeypatch):
    # Return the final latents instead of an image.
    monkeypatch.setattr("sd_editing.editing.decode_latents_to_pil", lambda _, latents: latents)
    image = Image.effect_noise((512, 512), 80).convert("RGB")
    inv = ddim_invert_store(pipe, image=image, prompt="a deer", num_inference_steps=4, capture_attention=False)
    assert all(a is None for _, a in inv["attns_all"])

    mask = torch.zeros(1, 1, 64, 64)
    mask[..., 16:40, 16:40] = 1
    single, combined = edit(pipe, inv, False, mask), edit(pipe, inv, True, mask)
    nothing_kept = edit(pipe, inv, False, torch.zeros(1, 1, 64, 64))

    source = inv["latents_all"][0][1]

    def similarity(latents, m):
        m = m.bool().expand_as(latents)
        return torch.corrcoef(torch.stack([latents[m], source[m]]))[0, 1].item()

    assert similarity(single, mask) > 0.95
    assert similarity(single, mask) > similarity(nothing_kept, mask)
    assert similarity(combined, mask) > 0.95
    assert not torch.equal(single, combined)
    # Reconstruction attention restores source latents outside the mask as well.
    assert similarity(combined, 1 - mask) > similarity(single, 1 - mask)
