"""
app/server.py — FastAPI backend serving the new UI
Run with: python app/server.py
Replaces Gradio entirely.
"""

import os
import sys
import uuid
import asyncio
import zipfile
from pathlib import Path
from typing import Optional

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from fastapi import FastAPI, File, UploadFile, Form, HTTPException, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from loguru import logger

from app.pipeline import ProductPhotoPipeline
from app.config import OUTPUT_DIR

app = FastAPI(title="AI Product Photo Generator")

# Serve static files (frontend)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Serve output images directly
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs("uploads", exist_ok=True)
app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")

# ── In-memory job store ────────────────────────────────────────────────────────
jobs: dict = {}


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/")
def index():
    return FileResponse("static/index.html")


@app.post("/api/process")
async def process_image(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    platform: str    = Form("amazon"),
):
    """Accept upload, start processing in background, return job_id immediately."""
    job_id   = str(uuid.uuid4())[:8]
    filename = f"uploads/input_{job_id}{Path(file.filename).suffix}"

    # Save upload
    content = await file.read()
    with open(filename, "wb") as f:
        f.write(content)

    # Init job
    jobs[job_id] = {
        "status":  "processing",
        "percent": 0,
        "message": "Starting...",
        "outputs": {},
        "elapsed": 0,
    }

    # Run pipeline in background thread
    background_tasks.add_task(_run_pipeline, job_id, filename, platform)

    return {"job_id": job_id}


@app.get("/api/status/{job_id}")
def get_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return jobs[job_id]


@app.get("/api/bulk-zip")
def download_bulk_zip():
    """Zip all recent outputs and return."""
    zip_path = os.path.join(OUTPUT_DIR, "bulk_export.zip")
    with zipfile.ZipFile(zip_path, "w") as zf:
        for f in Path(OUTPUT_DIR).glob("style_*.jpg"):
            zf.write(f, f.name)
        for f in Path(OUTPUT_DIR).glob("white_bg*.jpg"):
            zf.write(f, f.name)
        for f in Path(OUTPUT_DIR).glob("cutout*.png"):
            zf.write(f, f.name)
    return FileResponse(zip_path, filename="product_photos.zip", media_type="application/zip")


# ── Background pipeline runner ─────────────────────────────────────────────────

def _run_pipeline(job_id: str, image_path: str, platform: str):
    """Runs in background thread — updates jobs[job_id] with progress."""
    import time
    start = time.time()

    def on_progress(msg: str, pct: int):
        jobs[job_id]["percent"] = pct
        jobs[job_id]["message"] = msg

    try:
        pipeline = ProductPhotoPipeline(platform=platform)
        results  = pipeline.process(image_path, progress_cb=on_progress)

        # Build public URLs for each output
        outputs = {}
        outputs["white_bg"] = f"/outputs/{Path(results['white_bg_path']).name}"
        outputs["cutout"]   = f"/outputs/{Path(results['cutout_path']).name}"
        for key, path in results["outputs"].items():
            if key in ("white_bg", "white_bg_shadow"):
                continue
            outputs[key] = f"/outputs/{Path(path).name}"

        jobs[job_id].update({
            "status":  "done",
            "percent": 100,
            "message": f"Complete!",
            "outputs": outputs,
            "elapsed": results["processing_time"],
        })

    except Exception as e:
        logger.error(f"Job {job_id} failed: {e}")
        jobs[job_id].update({
            "status":  "error",
            "percent": 0,
            "message": str(e),
        })


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("uploads", exist_ok=True)
    os.makedirs("static",  exist_ok=True)

    logger.info("Starting AI Product Photo Generator — FastAPI mode")
    logger.info("Open: http://localhost:8000")

    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
