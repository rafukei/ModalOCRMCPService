"""
Modal worker for PDF OCR using DeepSeek-OCR-v2 model from HuggingFace.
Runs entirely on Modal GPU — no external API calls.
"""

import os
import base64
from io import BytesIO
import torch
from PIL import Image as PILImage

import modal
from modal import App, Image as ModalImage

# Modal app name
app = App("modal-ocr-mcp")

# HuggingFace model
MODEL_NAME = "deepseek-ai/deepseek-ocr-v2"

# Base image with GPU support and dependencies for vision models
modal_image = (
    ModalImage.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.0.0",
        "transformers>=4.40.0",
        "accelerate>=0.27.0",
        "pdf2image>=1.18.0",
        "Pillow>=10.0.0",
        "sentencepiece>=0.1.99",
    )
    .entrypoint([])
)


def pdf_bytes_to_images(pdf_bytes: bytes) -> list[bytes]:
    """
    Convert PDF bytes to a list of PNG image bytes (one per page).
    Uses pdf2image with poppler backend.
    """
    from pdf2image import convert_from_bytes

    images = convert_from_bytes(pdf_bytes, fmt="png", dpi=150)
    result = []
    for img in images:
        buf = BytesIO()
        img.save(buf, format="PNG")
        result.append(buf.getvalue())
    return result


def load_model():
    """
    Load DeepSeek-OCR-v2 model and processor from HuggingFace.
    Called once per Modal container cold-start.
    """
    from transformers import AutoModelForVision2Seq, AutoProcessor

    processor = AutoProcessor.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        device_map="auto",
        torch_dtype="auto",
    )
    return model, processor


@app.function(image=modal_image, gpu="a10g", timeout=600)
def ocr_pdf(pdf_bytes: bytes, language: str = "auto") -> dict:
    """
    Main Modal function: receive PDF bytes, return extracted text.

    Args:
        pdf_bytes: raw PDF file bytes
        language: "auto" or ISO 639-1 code (en, fi, sv, etc.)

    Returns:
        dict with keys: text (str), pages (int), language_detected (str)
    """
    if not pdf_bytes:
        raise ValueError("No PDF data provided")

    # Convert PDF to images
    images = pdf_bytes_to_images(pdf_bytes)

    if not images:
        raise ValueError("PDF has no pages")

    # Load model (cold start; Modal caches the container)
    model, processor = load_model()

    page_texts = []
    for i, img_bytes in enumerate(images):
        img = PILImage.open(BytesIO(img_bytes))

        # Build prompt based on language
        if language == "auto":
            prompt = "Perform OCR on this document and return all text exactly as it appears."
        else:
            prompt = f"Perform OCR on this document and return all text in {language} exactly as it appears."

        # Prepare inputs
        inputs = processor(
            text=prompt,
            images=img,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.cuda() if isinstance(v, torch.Tensor) else v
                   for k, v in inputs.items()}

        # Generate
        outputs = model.generate(
            **inputs,
            max_new_tokens=4096,
            do_sample=False,
        )

        # Decode
        generated_ids = outputs[0]
        text = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )[0]

        page_texts.append(text)

    full_text = "\n\n".join(page_texts)

    detected = language if language != "auto" else "auto-detected"

    return {
        "text": full_text,
        "pages": len(images),
        "language_detected": detected,
    }
