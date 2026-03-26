# AI Product Photo Generator

Turn any bad phone photo into professional product images for Amazon, Daraz, and Shopify.

---

## Setup (Your Machine — RX 480, CPU mode)

### Step 1 — Install Python 3.10+
Download from: https://www.python.org/downloads/

### Step 2 — Create virtual environment
```bash
python -m venv venv

# Windows:
venv\Scripts\activate

# Linux/Mac:
source venv/bin/activate
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Set up environment
```bash
# Copy the example env file
copy .env.example .env    # Windows
cp .env.example .env      # Linux

# Edit .env and add your free HuggingFace token
# Get it free at: https://huggingface.co/settings/tokens
```

### Step 5 — Run
```bash
python app/main.py
```

Open browser at: http://localhost:7860

---

## Setup (Friend's Machine — RTX 5060, GPU mode)

Do steps 1-4 above, then also install GPU packages:

```bash
pip install torch==2.3.1+cu121 --index-url https://download.pytorch.org/whl/cu121
pip install diffusers transformers accelerate xformers
```

Edit `.env`:
```
USE_LOCAL_GPU=true
GENERATION_BACKEND=local
```

---

## Project Structure

```
ai_product_photo/
├── app/
│   ├── main.py          ← Run this to start the app
│   ├── pipeline.py      ← Main processing orchestrator
│   └── config.py        ← All settings in one place
│
├── modules/
│   ├── enhancer.py      ← Denoise, sharpen, fix lighting (CPU)
│   ├── upscaler.py      ← Real-ESRGAN upscaling (CPU/GPU)
│   ├── segmentor.py     ← Background removal with rembg (CPU)
│   └── generator.py    ← AI scene generation (HF API / local / Replicate)
│
├── utils/
│   └── image_utils.py   ← Shared image helpers
│
├── outputs/             ← Generated images saved here
├── uploads/             ← Temporary upload storage
├── models/realesrgan/   ← Downloaded model weights (auto-downloaded)
├── .env.example         ← Copy to .env and fill in tokens
└── requirements.txt
```

---

## Pipeline Flow

```
Phone Photo (bad quality)
        ↓
   1. Validate & Load
        ↓
   2. Enhance (denoise + sharpen + fix lighting)    ← OpenCV, CPU
        ↓
   3. Upscale ×4 if low-res                          ← Real-ESRGAN, CPU
        ↓
   4. Remove Background                              ← rembg, CPU
        ↓
   5. Generate 4 Styles:
      - White Background    ← Direct compositing, FREE, instant
      - Luxury Dark         ← HuggingFace API / local SD
      - Social Media Ad     ← HuggingFace API / local SD
      - Studio Photo        ← HuggingFace API / local SD
        ↓
   6. Resize for platform (Amazon 2000px, Daraz 800px, etc.)
        ↓
   Output: 4 professional product images
```

---

## Cost

| Component         | Cost         |
|-------------------|--------------|
| Enhancement       | Free (local) |
| Upscaling         | Free (local) |
| Background removal| Free (local) |
| White BG output   | Free         |
| AI styles (dev)   | Free (HuggingFace tier, 1000/month) |
| AI styles (GPU)   | Free (friend's RTX 5060) |
| AI styles (prod)  | ~$0.016 per job (Replicate) |

---

## Troubleshooting

**rembg download is slow:**
First run downloads ~170MB model. Wait for it.

**Real-ESRGAN is slow:**
On CPU expect 1-3 min per image. Normal. On RTX 5060 it's ~5 seconds.

**HuggingFace returns 503:**
Model is loading. The code will auto-retry. Wait 30-60 seconds.

**Out of memory error:**
Reduce `REALESRGAN_SCALE` to 2 in config.py, or reduce `tile` size in upscaler.py.
