"""
utils/image_utils.py — Common image helpers used across all modules
"""

import os
import uuid
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np


def load_image(path: str) -> Image.Image:
    """Load any image and convert to RGB."""
    img = Image.open(path)
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")
    return img


def save_image(img: Image.Image, output_dir: str, prefix: str = "output", fmt: str = "JPEG") -> str:
    """Save image with a unique filename. Returns the saved path."""
    os.makedirs(output_dir, exist_ok=True)
    ext   = "jpg" if fmt == "JPEG" else "png"
    fname = f"{prefix}_{uuid.uuid4().hex[:8]}.{ext}"
    fpath = os.path.join(output_dir, fname)

    if fmt == "JPEG" and img.mode == "RGBA":
        # Flatten alpha onto white before saving as JPEG
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        bg.save(fpath, format="JPEG", quality=92)
    else:
        img.save(fpath, format=fmt)

    return fpath


def resize_for_platform(img: Image.Image, platform: str, sizes: dict) -> Image.Image:
    """Resize image to platform spec while keeping aspect ratio, pad with white."""
    target = sizes.get(platform, (2000, 2000))
    img    = img.convert("RGBA") if img.mode != "RGBA" else img

    img.thumbnail(target, Image.LANCZOS)

    canvas = Image.new("RGBA", target, (255, 255, 255, 255))
    offset = ((target[0] - img.width)  // 2,
              (target[1] - img.height) // 2)
    canvas.paste(img, offset, img if img.mode == "RGBA" else None)
    return canvas.convert("RGB")


def pil_to_numpy(img: Image.Image) -> np.ndarray:
    return np.array(img)


def numpy_to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(arr.astype(np.uint8))


def is_valid_image(path: str, max_mb: int = 20) -> tuple[bool, str]:
    """Check if file is a valid image within size limit."""
    supported = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    ext = Path(path).suffix.lower()

    if ext not in supported:
        return False, f"Format '{ext}' not supported. Use JPG, PNG, or WEBP."

    size_mb = os.path.getsize(path) / (1024 * 1024)
    if size_mb > max_mb:
        return False, f"File too large ({size_mb:.1f}MB). Max {max_mb}MB."

    try:
        Image.open(path).verify()
        return True, "OK"
    except Exception:
        return False, "File is corrupted or not a valid image."


def add_white_background(img: Image.Image) -> Image.Image:
    """Paste RGBA image onto pure white background."""
    if img.mode != "RGBA":
        return img.convert("RGB")
    bg = Image.new("RGB", img.size, (255, 255, 255))
    bg.paste(img, mask=img.split()[3])
    return bg


def add_shadow(img: Image.Image, offset: tuple = (8, 8),
               blur_radius: int = 12, opacity: int = 80) -> Image.Image:
    """Add a soft drop shadow below the product (makes it look premium)."""
    from PIL import ImageFilter

    if img.mode != "RGBA":
        img = img.convert("RGBA")

    shadow_layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    alpha        = img.split()[3]
    shadow_mask  = Image.new("L", img.size, 0)
    shadow_mask.paste(alpha, (0, 0))

    shadow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    shadow.paste((30, 30, 30, opacity), mask=shadow_mask)
    shadow = shadow.filter(ImageFilter.GaussianBlur(blur_radius))

    canvas = Image.new("RGBA", img.size, (255, 255, 255, 255))
    canvas.paste(shadow, offset, shadow)
    canvas.paste(img, (0, 0), img)
    return canvas.convert("RGB")
