"""
config.py — Central configuration for AI Product Photo Generator
Change settings here, nothing else needs to change.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── Machine profile ────────────────────────────────────────────────────────────
# Set to True on friend's RTX 5060 machine, False on your RX 480 machine
USE_LOCAL_GPU = os.getenv("USE_LOCAL_GPU", "false").lower() == "true"

# ── Generation backend ─────────────────────────────────────────────────────────
# "huggingface"  → free HF Inference API  (your machine, rate limited)
# "local"        → local diffusers on GPU  (friend's machine, unlimited & free)
# "replicate"    → paid Replicate API      (production, best quality)
GENERATION_BACKEND = os.getenv("GENERATION_BACKEND", "huggingface")

# ── API Keys (put these in .env file, never hardcode) ─────────────────────────
HUGGINGFACE_TOKEN = os.getenv("HUGGINGFACE_TOKEN", "")
REPLICATE_TOKEN   = os.getenv("REPLICATE_TOKEN", "")

# ── Model settings ─────────────────────────────────────────────────────────────
REMBG_MODEL       = "u2net"          # u2net | isnet-general-use (for glass/transparent)
REALESRGAN_MODEL  = "RealESRGAN_x4plus"
REALESRGAN_SCALE  = 4                # 2 = faster, 4 = better quality

# ── Output settings ────────────────────────────────────────────────────────────
OUTPUT_DIR        = "outputs"
UPLOAD_DIR        = "uploads"

# Standard sizes for each platform
PLATFORM_SIZES = {
    "daraz":     (800,  800),
    "amazon":    (2000, 2000),
    "shopify":   (2048, 2048),
    "instagram": (1080, 1080),
}

# ── Generation style prompts ───────────────────────────────────────────────────
STYLE_PROMPTS = {
    "white_bg": {
        "label":   "White Background",
        "desc":    "Amazon / Daraz listing ready",
        "prompt":  "product photography, pure white background, professional studio lighting, "
                   "sharp focus, high resolution, clean shadows, commercial product photo",
        "negative": "dirty background, gray, shadows, reflections, people, text, watermark",
    },
    "luxury": {
        "label":   "Luxury Dark",
        "desc":    "Premium brand style",
        "prompt":  "luxury product photography, dark moody background, dramatic studio lighting, "
                   "soft bokeh, premium feel, high-end commercial photo, cinematic",
        "negative": "cheap, low quality, bright background, flat lighting, amateur",
    },
    "social_ad": {
        "label":   "Social Media Ad",
        "desc":    "Instagram / Facebook ready",
        "prompt":  "vibrant colorful product advertisement, lifestyle background, bold colors, "
                   "social media style, eye-catching, modern, trendy, Instagram product photo",
        "negative": "boring, plain, dull, old fashioned, white background",
    },
    "studio": {
        "label":   "Studio Photo",
        "desc":    "Realistic soft lighting",
        "prompt":  "professional studio product photography, neutral gray background, "
                   "soft box lighting, realistic shadows, high detail, commercial catalog photo",
        "negative": "harsh shadows, overexposed, underexposed, blurry, noisy",
    },
}

# ── Processing settings ────────────────────────────────────────────────────────
MAX_UPLOAD_SIZE_MB  = 20
SUPPORTED_FORMATS   = [".jpg", ".jpeg", ".png", ".webp", ".bmp"]
JPEG_QUALITY        = 92             # Output JPEG quality
MAX_BULK_IMAGES     = 50             # Max images in one bulk job
