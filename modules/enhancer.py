"""
modules/enhancer.py — Image enhancement pipeline
Handles: denoising, sharpening, brightness/contrast fix, white balance
Runs entirely on CPU — no GPU needed.
"""

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from loguru import logger


class ImageEnhancer:
    """
    Fixes bad product photos before background removal.
    Works on low quality, blurry, poorly lit phone photos.
    """

    def enhance(self, img: Image.Image, verbose: bool = True) -> Image.Image:
        """
        Full enhancement pipeline. Call this on the raw uploaded image.
        Returns an enhanced PIL Image (RGB).
        """
        if verbose:
            logger.info("Starting enhancement pipeline...")

        arr = np.array(img.convert("RGB"))

        arr = self._fix_exposure(arr)
        if verbose: logger.info("  ✓ Exposure corrected")

        arr = self._white_balance(arr)
        if verbose: logger.info("  ✓ White balance adjusted")

        arr = self._denoise(arr)
        if verbose: logger.info("  ✓ Denoising applied")

        arr = self._sharpen(arr)
        if verbose: logger.info("  ✓ Sharpening applied")

        result = Image.fromarray(arr)

        result = self._boost_vibrance(result)
        if verbose: logger.info("  ✓ Vibrance boosted")

        if verbose:
            logger.info("Enhancement pipeline complete.")
        return result

    # ── Private methods ────────────────────────────────────────────────────────

    def _fix_exposure(self, arr: np.ndarray) -> np.ndarray:
        """
        CLAHE (Contrast Limited Adaptive Histogram Equalization).
        Fixes both underexposed and overexposed areas intelligently.
        Works in LAB color space so it doesn't shift colors.
        """
        lab  = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)

        clahe  = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_eq   = clahe.apply(l)

        lab_eq = cv2.merge([l_eq, a, b])
        result = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2RGB)
        return result

    def _white_balance(self, arr: np.ndarray) -> np.ndarray:
        """
        Gray world white balance assumption.
        Fixes yellow/blue color casts from phone cameras.
        """
        result = arr.astype(np.float32)

        mean_r = np.mean(result[:, :, 0])
        mean_g = np.mean(result[:, :, 1])
        mean_b = np.mean(result[:, :, 2])
        mean_gray = (mean_r + mean_g + mean_b) / 3

        if mean_r > 0:
            result[:, :, 0] = np.clip(result[:, :, 0] * (mean_gray / mean_r), 0, 255)
        if mean_g > 0:
            result[:, :, 1] = np.clip(result[:, :, 1] * (mean_gray / mean_g), 0, 255)
        if mean_b > 0:
            result[:, :, 2] = np.clip(result[:, :, 2] * (mean_gray / mean_b), 0, 255)

        return result.astype(np.uint8)

    def _denoise(self, arr: np.ndarray) -> np.ndarray:
        """
        Non-local means denoising — best quality for product photos.
        h=10 is gentle enough to preserve product texture/detail.
        """
        bgr    = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        denoised = cv2.fastNlMeansDenoisingColored(
            bgr,
            None,
            h=10,           # luminance filter strength
            hColor=10,      # color filter strength
            templateWindowSize=7,
            searchWindowSize=21
        )
        return cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB)

    def _sharpen(self, arr: np.ndarray) -> np.ndarray:
        """
        Unsharp masking — sharpens edges without adding noise.
        Good for bringing out product details.
        """
        bgr     = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        blurred = cv2.GaussianBlur(bgr, (0, 0), sigmaX=3)
        sharp   = cv2.addWeighted(bgr, 1.5, blurred, -0.5, 0)
        return cv2.cvtColor(sharp, cv2.COLOR_BGR2RGB)

    def _boost_vibrance(self, img: Image.Image) -> Image.Image:
        """
        Slight saturation and contrast boost.
        Makes product colors pop without looking fake.
        """
        img = ImageEnhance.Color(img).enhance(1.15)       # +15% saturation
        img = ImageEnhance.Contrast(img).enhance(1.08)    # +8% contrast
        return img


def enhance_image(img: Image.Image) -> Image.Image:
    """Convenience function — just call this."""
    return ImageEnhancer().enhance(img)
