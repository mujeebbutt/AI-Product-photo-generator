"""
modules/scene_composer.py — Professional product scene composer
Generates 4 distinct real styles — no white box artifacts.
Properly fills the entire canvas with each background.
"""

import numpy as np
from PIL import Image, ImageFilter, ImageEnhance, ImageDraw
from loguru import logger


def compose_all_styles(cutout: Image.Image, output_size: tuple = (1000, 1000)) -> dict:
    cutout = cutout.convert("RGBA")
    return {
        "white_bg":  compose_white(cutout, output_size),
        "luxury":    compose_luxury(cutout, output_size),
        "social_ad": compose_social(cutout, output_size),
        "studio":    compose_studio(cutout, output_size),
    }


# ── Style 1: White Background ──────────────────────────────────────────────────

def compose_white(cutout: Image.Image, size: tuple = (1000, 1000)) -> Image.Image:
    """Pure white — Amazon/Daraz listing ready."""
    canvas = Image.new("RGB", size, (255, 255, 255))
    _paste_product(canvas, cutout, shadow_color=(160,160,160), shadow_blur=20, shadow_opacity=80, shadow_offset=(5,10))
    return canvas


# ── Style 2: Luxury Dark ───────────────────────────────────────────────────────

def compose_luxury(cutout: Image.Image, size: tuple = (1000, 1000)) -> Image.Image:
    """Dark premium — full canvas deep gradient with glow and reflection."""
    w, h = size

    # Full canvas deep dark gradient
    canvas = _gradient_image(size, (8, 6, 14), (22, 16, 38))

    # Radial glow from center — fills canvas naturally
    glow_layer = Image.new("RGBA", size, (0,0,0,0))
    draw = ImageDraw.Draw(glow_layer)
    cx, cy = w//2, h//2
    for r in range(min(w,h)//2, 0, -8):
        t = r / (min(w,h)//2)
        alpha = int((1-t)**2 * 90)
        draw.ellipse([cx-r, cy-r, cx+r, cy+r], fill=(90, 50, 140, alpha))
    glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(60))
    canvas = Image.alpha_composite(canvas.convert("RGBA"), glow_layer).convert("RGB")

    # Light streak top — full width
    streak = Image.new("RGBA", size, (0,0,0,0))
    draw2  = ImageDraw.Draw(streak)
    draw2.polygon([(0,0),(w,0),(w,int(h*0.08)),(0,int(h*0.18))], fill=(255,255,255,15))
    canvas.paste(Image.new("RGB",size,(255,255,255)), (0,0), streak.filter(ImageFilter.GaussianBlur(20)).split()[3])

    # Reflection then product
    _paste_reflection(canvas, cutout, y_offset=20)
    _paste_product(canvas, cutout, shadow_color=(0,0,0), shadow_blur=35, shadow_opacity=180, shadow_offset=(0,18), y_offset=-25)
    return canvas


# ── Style 3: Social Media Ad ───────────────────────────────────────────────────

def compose_social(cutout: Image.Image, size: tuple = (1000, 1000)) -> Image.Image:
    """Bold colorful gradient — full canvas, product-color aware."""
    dom = _dominant_color(cutout)
    col_a, col_b = _social_colors(dom)

    # Full canvas diagonal gradient
    canvas = _gradient_image(size, col_a, col_b, "diagonal")

    # Large soft decorative circles — full canvas spread
    _draw_circles(canvas, col_a, col_b, size)

    _paste_product(canvas, cutout, shadow_color=(0,0,0), shadow_blur=28, shadow_opacity=110, shadow_offset=(6,12), y_offset=-15)
    return canvas


# ── Style 4: Studio Photo ──────────────────────────────────────────────────────

def compose_studio(cutout: Image.Image, size: tuple = (1000, 1000)) -> Image.Image:
    """Soft neutral studio — wall/floor split, contact shadow, highlight."""
    w, h = size

    # Wall (top 60%) + floor (bottom 40%) — fills full canvas
    wall_h  = int(h * 0.60)
    floor_h = h - wall_h
    canvas  = Image.new("RGB", size, (235, 233, 229))

    # Wall gradient
    wall  = _gradient_image((w, wall_h),  (242, 240, 236), (220, 218, 214), "vertical")
    floor = _gradient_image((w, floor_h), (200, 198, 194), (185, 183, 179), "vertical")
    canvas.paste(wall,  (0, 0))
    canvas.paste(floor, (0, wall_h))

    # Soft wall/floor seam line
    draw = ImageDraw.Draw(canvas)
    for i in range(3):
        draw.line([(0, wall_h+i), (w, wall_h+i)], fill=(170,168,165), width=1)

    # Top-left soft box light highlight
    hl = Image.new("RGBA", size, (0,0,0,0))
    ImageDraw.Draw(hl).ellipse([-w//3, -h//3, int(w*0.7), int(h*0.7)], fill=(255,255,255,22))
    hl = hl.filter(ImageFilter.GaussianBlur(100))
    canvas.paste(Image.new("RGB",size,(255,255,255)), (0,0), hl.split()[3])

    # Contact shadow ellipse on floor
    shadow_layer = Image.new("RGBA", size, (0,0,0,0))
    sdraw = ImageDraw.Draw(shadow_layer)
    max_w = int(min(w,h) * 0.72)
    sw    = int(max_w * 0.55)
    sh    = int(sw * 0.12)
    cx    = w//2
    sy    = wall_h + 10
    sdraw.ellipse([cx-sw//2, sy-sh//2, cx+sw//2, sy+sh//2], fill=(80,78,75,130))
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(14))
    canvas.paste(Image.new("RGB",size,(0,0,0)), (0,0), shadow_layer.split()[3])

    _paste_product(canvas, cutout, shadow_color=(130,128,125), shadow_blur=25, shadow_opacity=80, shadow_offset=(10,10), y_offset=-20)
    return canvas


# ── Core helpers ───────────────────────────────────────────────────────────────

def _paste_product(canvas: Image.Image, cutout: Image.Image,
                   shadow_color=(0,0,0), shadow_blur=20,
                   shadow_opacity=100, shadow_offset=(5,10),
                   y_offset=0, scale=0.72):
    """Scale cutout, add shadow, paste centered on canvas."""
    cw, ch = canvas.size
    max_w  = int(cw * scale)
    max_h  = int(ch * scale)
    ratio  = min(max_w/cutout.width, max_h/cutout.height)
    nw     = int(cutout.width  * ratio)
    nh     = int(cutout.height * ratio)
    scaled = cutout.resize((nw, nh), Image.LANCZOS)

    x = (cw - nw) // 2
    y = (ch - nh) // 2 + y_offset

    # Drop shadow
    shadow = Image.new("RGBA", canvas.size, (0,0,0,0))
    alpha  = scaled.split()[3]
    mask   = Image.new("L", (nw,nh), 0)
    mask.paste(alpha)
    shadow.paste((*shadow_color, shadow_opacity),
                 (x+shadow_offset[0], y+shadow_offset[1], x+nw+shadow_offset[0], y+nh+shadow_offset[1]),
                 mask)
    shadow = shadow.filter(ImageFilter.GaussianBlur(shadow_blur))
    canvas.paste(Image.new("RGB",canvas.size,(0,0,0)), (0,0), shadow.split()[3])

    # Product
    canvas.paste(scaled, (x, y), scaled)


def _paste_reflection(canvas: Image.Image, cutout: Image.Image,
                      y_offset=0, scale=0.72, opacity=50, fade=0.25):
    """Floor reflection — flipped, faded, below product."""
    cw, ch = canvas.size
    max_w  = int(cw * scale)
    max_h  = int(ch * scale)
    ratio  = min(max_w/cutout.width, max_h/cutout.height)
    nw     = int(cutout.width  * ratio)
    nh     = int(cutout.height * ratio)
    scaled = cutout.resize((nw, nh), Image.LANCZOS)
    flipped = scaled.transpose(Image.FLIP_TOP_BOTTOM)

    arr      = np.array(flipped.convert("RGBA"), dtype=np.float32)
    fade_rows = int(nh * fade)
    for row in range(fade_rows):
        arr[row, :, 3] *= (1 - row/fade_rows) * (opacity/255)
    arr[fade_rows:, :, 3] = 0

    ref = Image.fromarray(arr.clip(0,255).astype(np.uint8), "RGBA")
    layer = Image.new("RGBA", canvas.size, (0,0,0,0))
    x  = (cw - nw) // 2
    yp = (ch - nh) // 2 + y_offset
    layer.paste(ref, (x, yp + nh), ref)
    canvas.paste(Image.new("RGB", canvas.size, (0,0,0)), (0,0), layer.split()[3])


def _gradient_image(size, col_a, col_b, direction="vertical"):
    """Smooth gradient filling entire size."""
    w, h = size
    arr  = np.zeros((h, w, 3), dtype=np.float32)
    ca   = np.array(col_a, dtype=np.float32)
    cb   = np.array(col_b, dtype=np.float32)

    if direction == "vertical":
        t = np.linspace(0, 1, h).reshape(-1,1)
        arr = (ca * (1-t) + cb * t).reshape(h,1,3) * np.ones((1,w,1))
    elif direction == "diagonal":
        ys = np.linspace(0, 1, h).reshape(-1,1) * np.ones((1,w))
        xs = np.linspace(0, 1, w).reshape(1,-1) * np.ones((h,1))
        t  = (ys + xs) / 2
        for c in range(3):
            arr[:,:,c] = ca[c]*(1-t) + cb[c]*t

    return Image.fromarray(arr.clip(0,255).astype(np.uint8), "RGB")


def _draw_circles(canvas, col_a, col_b, size):
    """Large soft decorative circles spread across full canvas."""
    w, h   = size
    overlay = Image.new("RGBA", size, (0,0,0,0))
    draw   = ImageDraw.Draw(overlay)
    mid    = tuple(int((a+b)//2) for a,b in zip(col_a, col_b))

    circles = [
        (int(w*0.06),  int(h*0.10),  int(w*0.28), 40),
        (int(w*0.90),  int(h*0.85),  int(w*0.32), 35),
        (int(w*0.88),  int(h*0.08),  int(w*0.20), 28),
        (int(w*0.04),  int(h*0.90),  int(w*0.22), 25),
        (int(w*0.50),  int(h*0.92),  int(w*0.15), 20),
    ]
    for cx, cy, r, a in circles:
        draw.ellipse([cx-r, cy-r, cx+r, cy+r], fill=(*mid, a))

    blurred = overlay.filter(ImageFilter.GaussianBlur(55))
    canvas.paste(Image.new("RGB",size,(255,255,255)), (0,0), blurred.split()[3])


def _dominant_color(img: Image.Image) -> tuple:
    arr  = np.array(img.convert("RGBA"))
    mask = arr[:,:,3] > 128
    rgb  = arr[:,:,:3][mask]
    if len(rgb) == 0:
        return (80, 100, 200)
    return tuple(np.mean(rgb, axis=0).astype(int))


def _social_colors(dom: tuple) -> tuple:
    r, g, b = dom
    if r > g and r > b:
        return (220, 50, 30),  (255, 180, 0)
    elif g > r and g > b:
        return (10, 160, 130), (50, 220, 100)
    elif b > r and b > g:
        return (20, 50, 160),  (60, 130, 255)
    elif r > 140 and b > 140:
        return (120, 20, 200), (220, 60, 180)
    else:
        return (15, 200, 200), (20, 60, 255)
