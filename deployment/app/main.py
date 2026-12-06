import base64
import hashlib
import json
import time

from io import BytesIO
from pathlib import Path

import numpy as np
import onnxruntime as ort

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image, ImageOps

from .pixels import pixels


APP_DIR = Path(__file__).resolve().parent
BUNDLE_DIR = APP_DIR / "bundle"

MAX_FILE_SIZE = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000

with open(BUNDLE_DIR / "metadata.json", encoding="utf-8") as file:
    metadata = json.load(file)

MODEL_PATH = BUNDLE_DIR / metadata["model_file"]

sha256 = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()

if sha256 != metadata["sha256"]:
    raise RuntimeError("Контрольная сумма модели не совпадает")

session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"],
)

IMAGE_SIZE = metadata["image_size"]
INPUT_NAME = session.get_inputs()[0].name
OUTPUT_NAME = session.get_outputs()[0].name

app = FastAPI(title="Сегментация автомобилей")


def encode_image(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def segment_image(image):
    array = pixels(image, IMAGE_SIZE)
    input_array = np.expand_dims(array, axis=0)

    start = time.perf_counter()

    logits = session.run(
        [OUTPUT_NAME],
        {INPUT_NAME: input_array},
    )[0]

    latency = (time.perf_counter() - start) * 1000

    prediction = logits.argmax(axis=1)[0]

    mask = Image.fromarray(
        (prediction * 255).astype(np.uint8)
    )

    mask = mask.resize(
        image.size,
        Image.Resampling.NEAREST,
    )

    mask_array = np.asarray(mask)
    car_pixels = mask_array > 0

    image_array = np.asarray(
        image,
        dtype=np.float32,
    ).copy()

    image_array[car_pixels] = (
        image_array[car_pixels] * 0.5
        + np.array([255, 0, 0]) * 0.5
    )

    overlay = Image.fromarray(
        image_array.astype(np.uint8)
    )

    car_percent = float(car_pixels.mean() * 100)

    return mask, overlay, car_percent, latency


@app.get("/", response_class=HTMLResponse)
def index():
    return (APP_DIR / "index.html").read_text(
        encoding="utf-8"
    )


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": metadata["model_name"],
        "format": metadata["format"],
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    content = await file.read(MAX_FILE_SIZE + 1)

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Размер файла превышает 8 МБ",
        )

    try:
        with Image.open(BytesIO(content)) as source:
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise ValueError("Слишком большое изображение")

            image = ImageOps.exif_transpose(source).convert("RGB")

    except (OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(
            status_code=400,
            detail="Некорректное изображение",
        )

    mask, overlay, car_percent, latency = segment_image(image)

    return {
        "mask": encode_image(mask),
        "result": encode_image(overlay),
        "car_percent": round(car_percent, 2),
        "latency_ms": round(latency, 2),
        "model": metadata["model_name"],
        "format": metadata["format"],
    }