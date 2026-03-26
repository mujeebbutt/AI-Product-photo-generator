"""
modules/generator.py — Scene generation router
Routes between:
  - scene_composer (default, free, no API, works on any machine)
  - Local diffusers  (friend's RTX 5060, free, best quality)
  - Replicate API    (production, paid, best quality)
"""

import io
import os
import requests
from PIL import Image
from loguru import logger

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from app.config import GENERATION_BACKEND, REPLICATE_TOKEN, STYLE_PROMPTS
from modules.scene_composer import compose_all_styles, compose_white, compose_luxury, compose_social, compose_studio


# ── Public API ─────────────────────────────────────────────────────────────────

def generate_all_styles(product_img: Image.Image, output_size: tuple = (1000, 1000)) -> dict:
    """
    Generate all 4 professional styles.
    Returns {style_key: PIL Image (RGB)}
    """
    cutout = product_img.convert("RGBA")

    if GENERATION_BACKEND == "local":
        logger.info("Using local GPU (diffusers) for generation...")
        return _generate_all_local(cutout)

    elif GENERATION_BACKEND == "replicate":
        logger.info("Using Replicate API for generation...")
        return _generate_all_replicate(cutout)

    else:
        logger.info("Using scene composer (free, no API)...")
        return _generate_scene_composer(cutout, output_size)


def generate_scene(product_img: Image.Image, style_key: str = "white_bg") -> Image.Image:
    """Generate a single style."""
    cutout = product_img.convert("RGBA")
    results = generate_all_styles(cutout)
    return results.get(style_key, compose_white(cutout))


# ── Scene composer (default — free, no API, works everywhere) ─────────────────

def _generate_scene_composer(cutout: Image.Image, output_size: tuple = (1000, 1000)) -> dict:
    logger.info("  Composing scenes with PIL renderer...")
    results = compose_all_styles(cutout, output_size=output_size)
    for key in results:
        logger.info(f"  done: {key}")
    return results


# ── Local diffusers (friend's RTX 5060) ───────────────────────────────────────

_local_pipe = None

def _generate_all_local(cutout: Image.Image) -> dict:
    """
    Use local Stable Diffusion on RTX 5060.
    Falls back to scene_composer if torch/diffusers not installed.
    """
    global _local_pipe
    try:
        import torch
        from diffusers import StableDiffusionXLImg2ImgPipeline

        if _local_pipe is None:
            logger.info("Loading SDXL locally (first run ~2min)...")
            _local_pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
                "stabilityai/stable-diffusion-xl-refiner-1.0",
                torch_dtype=torch.float16,
                variant="fp16",
                use_safetensors=True,
            ).to("cuda")
            _local_pipe.enable_xformers_memory_efficient_attention()
            logger.info("SDXL loaded.")

        results = {}
        ref_img = cutout.convert("RGB").resize((1024, 1024), Image.LANCZOS)

        for style_key, style in STYLE_PROMPTS.items():
            if style_key == "white_bg":
                results[style_key] = compose_white(cutout)
                continue
            output = _local_pipe(
                prompt=style["prompt"],
                negative_prompt=style["negative"],
                image=ref_img,
                strength=0.65,
                num_inference_steps=30,
                guidance_scale=7.5,
            ).images[0]
            results[style_key] = output
            logger.info(f"  ✓ {style_key} generated locally")

        return results

    except ImportError:
        logger.warning("torch/diffusers not installed — falling back to scene composer.")
        logger.warning("To use GPU: pip install torch diffusers transformers accelerate xformers")
        return _generate_scene_composer(cutout)

    except Exception as e:
        logger.error(f"Local generation failed: {e} — falling back to scene composer.")
        return _generate_scene_composer(cutout)


# ── Replicate API (production) ─────────────────────────────────────────────────

def _generate_all_replicate(cutout: Image.Image) -> dict:
    """
    Use Replicate API — ~$0.016 per job (4 images × $0.004).
    Use in production when charging customers.
    Falls back to scene_composer if token missing.
    """
    if not REPLICATE_TOKEN:
        logger.warning("REPLICATE_TOKEN not set — falling back to scene composer.")
        return _generate_scene_composer(cutout)

    try:
        import replicate
        results = {"white_bg": compose_white(cutout)}

        for style_key, style in STYLE_PROMPTS.items():
            if style_key == "white_bg":
                continue
            buf = io.BytesIO()
            cutout.convert("RGB").save(buf, format="PNG")
            buf.seek(0)

            output = replicate.run(
                "stability-ai/sdxl:39ed52f2319f9300b45ed8d17a7ac7eb2a1fb1cf3c166a6e2b7b3c82dc148f7",
                input={
                    "prompt": style["prompt"],
                    "negative_prompt": style["negative"],
                    "image": buf,
                    "strength": 0.65,
                    "num_outputs": 1,
                }
            )
            img_url  = output[0]
            response = requests.get(img_url, timeout=60)
            results[style_key] = Image.open(io.BytesIO(response.content)).convert("RGB")
            logger.info(f"  ✓ {style_key} from Replicate")

        return results

    except Exception as e:
        logger.error(f"Replicate failed: {e} — falling back to scene composer.")
        return _generate_scene_composer(cutout)
