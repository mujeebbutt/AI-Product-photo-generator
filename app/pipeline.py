"""
pipeline.py — Main orchestrator
"""

import os
import time
from PIL import Image
from loguru import logger
from typing import Callable

import sys
sys.path.append(os.path.dirname(__file__))

from app.config import OUTPUT_DIR, PLATFORM_SIZES
from modules.enhancer  import enhance_image
from modules.upscaler  import upscale_image, should_upscale
from modules.segmentor import remove_background_auto
from modules.generator import generate_all_styles
from utils.image_utils import (
    load_image, save_image, resize_for_platform,
    add_white_background, add_shadow, is_valid_image
)


class ProductPhotoPipeline:

    def __init__(self, platform: str = "amazon"):
        self.platform = platform

    def process(self, image_path: str, progress_cb: Callable = None) -> dict:

        start = time.time()

        def progress(msg: str, pct: int):
            logger.info(f"[{pct}%] {msg}")
            if progress_cb:
                progress_cb(msg, pct)

        progress("Validating image...", 2)
        valid, error = is_valid_image(image_path)
        if not valid:
            raise ValueError(f"Invalid image: {error}")

        progress("Loading image...", 5)
        img = load_image(image_path)
        logger.info(f"Loaded image: {img.size[0]}x{img.size[1]}px")

        progress("Enhancing image quality...", 15)
        img = enhance_image(img)
        enhanced_path = save_image(img, OUTPUT_DIR, prefix="enhanced", fmt="JPEG")

        if should_upscale(img):
            progress("Upscaling low-res image (1-2 min on CPU)...", 30)
            img = upscale_image(img, scale=4)
        else:
            progress("Resolution OK - skipping upscale.", 30)

        progress("Removing background...", 50)
        cutout = remove_background_auto(img)
        cutout_path = save_image(cutout, OUTPUT_DIR, prefix="cutout", fmt="PNG")

        # Keep RGBA cutout — pass directly to scene composer, never flatten first
        progress("Creating white background version...", 65)
        cutout_rgba     = cutout.convert("RGBA")
        target_size     = PLATFORM_SIZES.get(self.platform, (1000, 1000))
        white_bg        = add_white_background(cutout_rgba)
        white_bg_shadow = add_shadow(cutout_rgba)
        white_bg_path   = save_image(white_bg,        OUTPUT_DIR, prefix="white_bg", fmt="JPEG")
        shadow_path     = save_image(white_bg_shadow, OUTPUT_DIR, prefix="shadow",   fmt="JPEG")

        # Pass RGBA cutout + target canvas size — scene composer handles sizing internally
        progress("Generating product scenes (4 styles)...", 70)
        ai_outputs = generate_all_styles(cutout_rgba, output_size=target_size)

        output_paths = {"white_bg": white_bg_path, "white_bg_shadow": shadow_path}
        for style_key, style_img in ai_outputs.items():
            if style_key == "white_bg":
                output_paths["white_bg"] = save_image(style_img, OUTPUT_DIR, prefix="white_bg_final", fmt="JPEG")
                continue
            path = save_image(style_img, OUTPUT_DIR, prefix=f"style_{style_key}", fmt="JPEG")
            output_paths[style_key] = path
            progress(f"  done: {style_key}", 80)

        elapsed = round(time.time() - start, 1)
        progress(f"Complete! Processed in {elapsed}s", 100)

        return {
            "enhanced_path":   enhanced_path,
            "cutout_path":     cutout_path,
            "white_bg_path":   white_bg_path,
            "outputs":         output_paths,
            "processing_time": elapsed,
        }

    def process_bulk(self, image_paths: list, progress_cb: Callable = None) -> list:
        results = []
        total   = len(image_paths)
        for i, path in enumerate(image_paths):
            if progress_cb:
                progress_cb(f"Processing image {i+1}/{total}...", int(i/total*100))
            try:
                result = self.process(path)
                result["source"] = path
                results.append(result)
            except Exception as e:
                logger.error(f"Failed {path}: {e}")
                results.append({"source": path, "error": str(e)})
        return results
