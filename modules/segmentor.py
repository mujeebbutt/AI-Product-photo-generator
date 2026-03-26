"""
modules/segmentor.py — Background removal using onnxruntime directly
No rembg, no pymatting, no numba — works on any machine.
Uses U2Net model directly via onnxruntime.
"""

import os
import urllib.request
import numpy as np
from PIL import Image
from loguru import logger

try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    logger.warning("onnxruntime not installed. Run: pip install onnxruntime")

# U2Net ONNX model — downloaded once, cached locally
MODEL_URL  = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx"
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "u2net.onnx")

_session = None  # cached onnx session


def _download_model():
    """Download U2Net ONNX model if not already present."""
    os.makedirs(os.path.dirname(os.path.abspath(MODEL_PATH)), exist_ok=True)

    if os.path.exists(MODEL_PATH):
        return

    logger.info("Downloading U2Net model (~170MB, first time only)...")

    def progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        pct = min(100, int(downloaded * 100 / total_size))
        print(f"\r  Downloading U2Net... {pct}%", end="", flush=True)

    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH, reporthook=progress)
    print()
    logger.info(f"Model saved to: {MODEL_PATH}")


def _get_session():
    """Load and cache ONNX session."""
    global _session
    if _session is None:
        _download_model()
        logger.info("Loading U2Net ONNX model...")
        _session = ort.InferenceSession(
            MODEL_PATH,
            providers=["CPUExecutionProvider"]
        )
        logger.info("U2Net model loaded.")
    return _session


def _preprocess(img: Image.Image) -> np.ndarray:
    """Resize and normalize image for U2Net input."""
    img_resized = img.convert("RGB").resize((320, 320), Image.LANCZOS)
    arr = np.array(img_resized, dtype=np.float32) / 255.0

    # Normalize with ImageNet mean/std
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    arr  = (arr - mean) / std

    # NCHW format
    arr = arr.transpose(2, 0, 1)
    arr = np.expand_dims(arr, 0).astype(np.float32)
    return arr


def _postprocess(mask: np.ndarray, original_size: tuple) -> Image.Image:
    """Convert U2Net output mask to PIL alpha mask at original size."""
    mask = mask.squeeze()

    # Normalize to 0-255
    mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
    mask = (mask * 255).astype(np.uint8)

    mask_img = Image.fromarray(mask, mode="L")
    mask_img = mask_img.resize(original_size, Image.LANCZOS)
    return mask_img


def remove_background(img: Image.Image, post_process: bool = True) -> Image.Image:
    """
    Remove background from a product image.

    Args:
        img:          Input PIL image
        post_process: Clean up rough edges

    Returns:
        RGBA PIL image with background removed (transparent)
    """
    if not ONNX_AVAILABLE:
        raise RuntimeError("onnxruntime not installed. Run: pip install onnxruntime")

    logger.info("Removing background with U2Net...")

    original_size = img.size
    session = _get_session()

    # Run inference
    input_arr  = _preprocess(img)
    input_name = session.get_inputs()[0].name
    outputs    = session.run(None, {input_name: input_arr})

    # U2Net returns multiple outputs — first one (d0) is the best
    mask       = outputs[0]
    alpha_mask = _postprocess(mask, original_size)

    if post_process:
        alpha_mask = _clean_mask(alpha_mask)

    # Apply mask as alpha channel
    result = img.convert("RGBA")
    result.putalpha(alpha_mask)

    logger.info("Background removed successfully.")
    return result


def _clean_mask(mask: Image.Image, threshold: int = 127) -> Image.Image:
    """
    Sharpen the mask edges — makes cutout look cleaner.
    Pixels above threshold become fully opaque, below become transparent.
    """
    arr = np.array(mask)
    arr = np.where(arr > threshold, 255, arr)
    arr = np.where(arr < 30, 0, arr)
    return Image.fromarray(arr.astype(np.uint8), mode="L")


def remove_background_auto(img: Image.Image) -> Image.Image:
    """Auto remove background — single model works well for most products."""
    return remove_background(img)
