"""
app/main.py — Gradio web interface
Run with: python app/main.py
"""

import os
import sys
import zipfile
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import gradio as gr
from loguru import logger
from app.pipeline import ProductPhotoPipeline
from app.config import PLATFORM_SIZES, STYLE_PROMPTS, MAX_BULK_IMAGES


# ── Single image processing ────────────────────────────────────────────────────

def process_single(image, platform):
    if image is None:
        return [None] * 6 + ["Please upload an image first."]

    temp_path = "uploads/temp_input.jpg"
    os.makedirs("uploads", exist_ok=True)
    image.save(temp_path, format="JPEG", quality=95)

    status_log = []

    def on_progress(msg, pct):
        status_log.append(f"[{pct}%] {msg}")

    try:
        pipeline = ProductPhotoPipeline(platform=platform.lower())
        results  = pipeline.process(temp_path, progress_cb=on_progress)

        from PIL import Image as PILImage
        outputs = results["outputs"]

        white_bg = PILImage.open(results["white_bg_path"])
        cutout   = PILImage.open(results["cutout_path"])
        luxury   = PILImage.open(outputs.get("luxury",    results["white_bg_path"]))
        social   = PILImage.open(outputs.get("social_ad", results["white_bg_path"]))
        studio   = PILImage.open(outputs.get("studio",    results["white_bg_path"]))

        status = "\n".join(status_log)
        status += f"\n\n✅ Done in {results['processing_time']}s"

        return white_bg, cutout, luxury, social, studio, status

    except Exception as e:
        logger.error(f"Processing failed: {e}")
        error_msg = "\n".join(status_log) + f"\n\n❌ Error: {str(e)}"
        return [None] * 5 + [error_msg]


# ── Build UI ───────────────────────────────────────────────────────────────────

def build_ui():
    css = """
    .status-box textarea { font-family: monospace; font-size: 12px; }
    footer { display: none !important; }
    """

    with gr.Blocks(title="AI Product Photo Generator") as demo:

        gr.Markdown("# 🛍️ AI Product Photo Generator\n**For Daraz, Amazon & Shopify sellers** — Turn any phone photo into professional product images.")

        with gr.Tabs():

            # ── Tab 1: Single Image ────────────────────────────────────────────
            with gr.TabItem("Single Image"):
                with gr.Row():
                    with gr.Column(scale=1):
                        input_img = gr.Image(
                            label="Upload Product Photo",
                            type="pil",
                            height=300,
                        )
                        platform = gr.Dropdown(
                            label="Target Platform",
                            choices=["Amazon", "Daraz", "Shopify", "Instagram"],
                            value="Amazon",
                        )
                        process_btn = gr.Button(
                            "✨ Generate Professional Photos",
                            variant="primary",
                            size="lg",
                        )
                        status_box = gr.Textbox(
                            label="Processing Log",
                            lines=10,
                            interactive=False,
                            elem_classes=["status-box"],
                        )

                    with gr.Column(scale=2):
                        gr.Markdown("### Output Images")
                        with gr.Row():
                            out_white  = gr.Image(label="⬜ White Background", height=250, format="jpeg")
                            out_cutout = gr.Image(label="✂️ Transparent Cutout", height=250, format="png")
                        with gr.Row():
                            out_luxury = gr.Image(label="🖤 Luxury Dark", height=250, format="jpeg")
                            out_social = gr.Image(label="🎨 Social Media Ad", height=250, format="jpeg")
                        with gr.Row():
                            out_studio = gr.Image(label="💡 Studio Photo", height=250, format="jpeg")

                process_btn.click(
                    fn=process_single,
                    inputs=[input_img, platform],
                    outputs=[out_white, out_cutout, out_luxury, out_social, out_studio, status_box],
                    show_progress="full",
                )

            # ── Tab 2: Bulk Processing ─────────────────────────────────────────
            with gr.TabItem("Bulk Processing"):
                gr.Markdown(f"Upload up to **{MAX_BULK_IMAGES} images** at once. Download all outputs as ZIP.")

                bulk_input    = gr.File(label=f"Upload Images (max {MAX_BULK_IMAGES})", file_count="multiple", file_types=["image"])
                bulk_platform = gr.Dropdown(label="Target Platform", choices=["Amazon", "Daraz", "Shopify", "Instagram"], value="Daraz")
                bulk_btn      = gr.Button("Process All Images", variant="primary")
                bulk_status   = gr.Textbox(label="Progress", lines=10, interactive=False)
                bulk_download = gr.File(label="Download Results (ZIP)", visible=False)

                def process_bulk(files, platform):
                    if not files:
                        return "No files uploaded.", gr.update(visible=False)

                    paths = [f.name for f in files[:MAX_BULK_IMAGES]]
                    log   = [f"Processing {len(paths)} images for {platform}...\n"]

                    pipeline = ProductPhotoPipeline(platform=platform.lower())

                    def on_progress(msg, pct):
                        log.append(f"[{pct}%] {msg}")

                    results = pipeline.process_bulk(paths, progress_cb=on_progress)

                    success = sum(1 for r in results if "error" not in r)
                    failed  = len(results) - success
                    log.append(f"\n✅ Completed: {success}/{len(results)} images")
                    if failed:
                        log.append(f"❌ Failed: {failed} images")

                    zip_path = "outputs/bulk_results.zip"
                    with zipfile.ZipFile(zip_path, "w") as zf:
                        for r in results:
                            if "error" not in r:
                                for key, path in r.get("outputs", {}).items():
                                    if os.path.exists(path):
                                        zf.write(path, os.path.basename(path))

                    return "\n".join(log), gr.update(value=zip_path, visible=True)

                bulk_btn.click(
                    fn=process_bulk,
                    inputs=[bulk_input, bulk_platform],
                    outputs=[bulk_status, bulk_download],
                )

            # ── Tab 3: Info ────────────────────────────────────────────────────
            with gr.TabItem("Info"):
                gr.Markdown(f"""
## Platform Output Sizes
| Platform | Size |
|----------|------|
| Amazon   | 2000×2000px |
| Daraz    | 800×800px   |
| Shopify  | 2048×2048px |
| Instagram| 1080×1080px |

## Generation Backend
Current: `{os.getenv('GENERATION_BACKEND', 'composer')}`

- **composer** — Free, no API, works on your machine right now
- **local** — Free, needs friend's RTX 5060 + `pip install torch diffusers`
- **replicate** — Paid (~$0.016/job), best AI quality for production

To switch backend, edit `.env`:
```
GENERATION_BACKEND=local
```
                """)

    return demo


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("uploads", exist_ok=True)

    logger.info("Starting AI Product Photo Generator...")
    logger.info(f"Generation backend: {os.getenv('GENERATION_BACKEND', 'composer')}")

    demo = build_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        inbrowser=True,
        theme=gr.themes.Soft(),
        css=".status-box textarea { font-family: monospace; } footer { display: none !important; }",
    )
