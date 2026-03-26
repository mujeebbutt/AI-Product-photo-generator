"""
modules/upscaler.py — Image upscaling using Real-ESRGAN
Converts low-res phone photos to high-res output.
Runs on CPU (slow ~60s) or GPU if available.
"""

import os
import numpy as np
from PIL import Image
from loguru import logger


def upscale_image(img: Image.Image, scale: int = 4, tile: int = 256) -> Image.Image:
    """
    Upscale image using Real-ESRGAN.

    Args:
        img:   Input PIL image
        scale: Upscale factor — 4 (best quality) or 2 (faster)
        tile:  Tile size for processing. Lower = less memory. 256 is safe for 8GB.

    Returns:
        Upscaled PIL image
    """
    try:
        from realesrgan import RealESRGANer
        from basicsr.archs.rrdbnet_arch import RRDBNet
        import torch

        logger.info(f"Upscaling ×{scale} with Real-ESRGAN...")

        model = RRDBNet(
            num_in_ch=3, num_out_ch=3,
            num_feat=64, num_block=23, num_grow_ch=32,
            scale=scale
        )

        model_path = _get_model_path(scale)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"  Running on: {device}")

        upsampler = RealESRGANer(
            scale=scale,
            model_path=model_path,
            model=model,
            tile=tile,
            tile_pad=10,
            pre_pad=0,
            half=False,             # half=True is faster but needs NVIDIA GPU
            device=device,
        )

        arr    = np.array(img.convert("RGB"))
        output, _ = upsampler.enhance(arr, outscale=scale)
        result = Image.fromarray(output)

        logger.info(f"  Upscaled: {img.size} → {result.size}")
        return result

    except ImportError:
        logger.warning("Real-ESRGAN not installed. Using Pillow fallback (lower quality).")
        return _fallback_upscale(img, scale)

    except Exception as e:
        logger.error(f"Real-ESRGAN failed: {e}. Using fallback.")
        return _fallback_upscale(img, scale)


def _get_model_path(scale: int) -> str:
    """
    Return path to Real-ESRGAN model weights.
    Downloads automatically on first use.
    """
    model_dir = os.path.join(os.path.dirname(__file__), "..", "models", "realesrgan")
    os.makedirs(model_dir, exist_ok=True)

    model_name = f"RealESRGAN_x{scale}plus.pth"
    model_path = os.path.join(model_dir, model_name)

    if not os.path.exists(model_path):
        logger.info(f"Downloading Real-ESRGAN model ({model_name})...")
        _download_model(model_name, model_path)

    return model_path


def _download_model(model_name: str, save_path: str):
    """Download Real-ESRGAN model from GitHub releases."""
    import urllib.request

    url = f"https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/{model_name}"
    logger.info(f"  Downloading from: {url}")

    def progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        pct = min(100, downloaded * 100 // total_size)
        print(f"\r  Downloading... {pct}%", end="", flush=True)

    urllib.request.urlretrieve(url, save_path, reporthook=progress)
    print()
    logger.info(f"  Model saved to: {save_path}")


def _fallback_upscale(img: Image.Image, scale: int) -> Image.Image:
    """
    Pillow LANCZOS upscale — lower quality than ESRGAN but always works.
    Used when Real-ESRGAN is not installed.
    """
    new_size = (img.width * scale, img.height * scale)
    return img.resize(new_size, Image.LANCZOS)


def should_upscale(img: Image.Image, min_dimension: int = 800) -> bool:
    """Return True if image is below minimum resolution and needs upscaling."""
    return min(img.width, img.height) < min_dimension
