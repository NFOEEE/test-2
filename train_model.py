from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.js"

SEED = 74291
SOURCE_SIZE = 112
SIZE = 28
HIDDEN = 96
SAMPLES_PER_DIGIT = 520
EPOCHS = 72
BATCH_SIZE = 160
LEARNING_RATE = 0.75
WEIGHT_DECAY = 1e-4


def find_fonts() -> list[Path]:
    fonts_dir = Path("C:/Windows/Fonts")
    preferred = [
        "arial.ttf",
        "arialbd.ttf",
        "segoeui.ttf",
        "segoeuib.ttf",
        "calibri.ttf",
        "calibrib.ttf",
        "tahoma.ttf",
        "tahomabd.ttf",
        "verdana.ttf",
        "verdanab.ttf",
        "georgia.ttf",
        "georgiab.ttf",
        "times.ttf",
        "timesbd.ttf",
        "consola.ttf",
    ]
    paths = [fonts_dir / name for name in preferred if (fonts_dir / name).exists()]
    if paths:
        return paths
    return sorted(fonts_dir.glob("*.ttf"))[:12]


def image_to_vector(image: Image.Image) -> np.ndarray:
    image = image.convert("L")
    arr = 1.0 - np.asarray(image, dtype=np.float32) / 255.0
    ys, xs = np.where(arr > 0.08)
    if len(xs) == 0:
        return np.zeros(SIZE * SIZE, dtype=np.float32)

    min_x, max_x = int(xs.min()), int(xs.max())
    min_y, max_y = int(ys.min()), int(ys.max())
    crop_w = max_x - min_x + 1
    crop_h = max_y - min_y + 1
    pad = int(round(max(crop_w, crop_h) * 0.18))

    sx = max(0, min_x - pad)
    sy = max(0, min_y - pad)
    ex = min(image.width, max_x + pad + 1)
    ey = min(image.height, max_y + pad + 1)
    crop = image.crop((sx, sy, ex, ey))

    fit = 20.0 / max(crop.width, crop.height)
    target_w = max(1, int(round(crop.width * fit)))
    target_h = max(1, int(round(crop.height * fit)))
    crop = crop.resize((target_w, target_h), Image.Resampling.LANCZOS)

    normalized = Image.new("L", (SIZE, SIZE), 255)
    normalized.paste(crop, ((SIZE - target_w) // 2, (SIZE - target_h) // 2))

    vector = 1.0 - np.asarray(normalized, dtype=np.float32) / 255.0
    vector = np.power(np.clip(vector, 0.0, 1.0), 0.85)
    vector = center_mass(vector)
    vector = soften(vector)
    norm = float(np.linalg.norm(vector))
    if norm > 1e-6:
        vector = vector / norm
    return vector.reshape(-1).astype(np.float32)


def center_mass(vector: np.ndarray) -> np.ndarray:
    mass = float(vector.sum())
    if mass <= 1e-6:
        return vector

    grid_y, grid_x = np.indices(vector.shape)
    cx = float((grid_x * vector).sum() / mass)
    cy = float((grid_y * vector).sum() / mass)
    shift_x = int(round(SIZE / 2 - cx))
    shift_y = int(round(SIZE / 2 - cy))
    shifted = np.zeros_like(vector)

    y_from = max(0, -shift_y)
    y_to = min(SIZE, SIZE - shift_y)
    x_from = max(0, -shift_x)
    x_to = min(SIZE, SIZE - shift_x)
    shifted[y_from + shift_y : y_to + shift_y, x_from + shift_x : x_to + shift_x] = vector[
        y_from:y_to, x_from:x_to
    ]
    return shifted


def soften(vector: np.ndarray) -> np.ndarray:
    padded = np.pad(vector, 1, mode="constant")
    total = padded[1:-1, 1:-1] * 4.0
    total += padded[:-2, 1:-1] + padded[2:, 1:-1]
    total += padded[1:-1, :-2] + padded[1:-1, 2:]
    total += padded[:-2, :-2] + padded[:-2, 2:] + padded[2:, :-2] + padded[2:, 2:]
    return np.clip(total / 12.0, 0.0, 1.0)


def render_font_digit(digit: int, font_paths: list[Path], rng: np.random.Generator) -> Image.Image:
    image = Image.new("L", (SOURCE_SIZE, SOURCE_SIZE), 255)
    draw = ImageDraw.Draw(image)
    font_path = random.choice(font_paths)
    size = int(rng.integers(70, 101))
    font = ImageFont.truetype(str(font_path), size=size)
    text = str(digit)
    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=0)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    x = SOURCE_SIZE / 2 - text_w / 2 - bbox[0] + float(rng.normal(0, 4.2))
    y = SOURCE_SIZE / 2 - text_h / 2 - bbox[1] + float(rng.normal(3, 4.2))
    stroke_width = int(rng.choice([0, 0, 1, 1, 2, 3]))
    draw.text((x, y), text, font=font, fill=0, stroke_width=stroke_width, stroke_fill=0)
    return augment_image(image, rng, angle=18)


def jitter_points(points: list[tuple[float, float]], rng: np.random.Generator, amount: float) -> list[tuple[float, float]]:
    return [(x + float(rng.normal(0, amount)), y + float(rng.normal(0, amount))) for x, y in points]


def make_loop(cx: float, cy: float, rx: float, ry: float, rng: np.random.Generator, steps: int = 46) -> list[tuple[float, float]]:
    start = float(rng.uniform(-0.4, 0.4))
    points = []
    for i in range(steps + 1):
        t = start + math.tau * i / steps
        points.append((cx + math.cos(t) * rx, cy + math.sin(t) * ry))
    return jitter_points(points, rng, 1.1)


def draw_poly(draw: ImageDraw.ImageDraw, points: list[tuple[float, float]], width: int) -> None:
    draw.line(points, fill=0, width=width, joint="curve")
    radius = max(2, width // 2)
    for x, y in (points[0], points[-1]):
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=0)


def render_stroke_digit(digit: int, rng: np.random.Generator) -> Image.Image:
    image = Image.new("L", (SOURCE_SIZE, SOURCE_SIZE), 255)
    draw = ImageDraw.Draw(image)
    width = int(rng.integers(8, 15))
    variant = int(rng.integers(0, 3))

    if digit == 0:
        draw_poly(draw, make_loop(56, 57, 25 + rng.normal(0, 2), 36 + rng.normal(0, 2), rng), width)
    elif digit == 1:
        pts = [(55, 24), (55, 91)] if variant == 0 else [(43, 36), (57, 23), (57, 91)]
        draw_poly(draw, jitter_points(pts, rng, 2.5), width)
        if variant == 2:
            draw_poly(draw, jitter_points([(43, 91), (72, 91)], rng, 2), max(5, width - 2))
    elif digit == 2:
        pts = [(34, 34), (45, 23), (70, 24), (82, 39), (72, 57), (51, 71), (35, 91), (84, 91)]
        draw_poly(draw, jitter_points(pts, rng, 2.4), width)
    elif digit == 3:
        pts = [(35, 27), (77, 27), (63, 52), (80, 58), (75, 84), (37, 86)]
        draw_poly(draw, jitter_points(pts, rng, 2.7), width)
    elif digit == 4:
        pts = [(76, 23), (35, 66), (85, 66)]
        draw_poly(draw, jitter_points(pts, rng, 2.2), width)
        draw_poly(draw, jitter_points([(74, 26), (74, 92)], rng, 2.2), width)
    elif digit == 5:
        pts = [(80, 26), (39, 26), (37, 52), (66, 52), (83, 65), (77, 86), (42, 88)]
        draw_poly(draw, jitter_points(pts, rng, 2.4), width)
    elif digit == 6:
        pts = [(76, 26), (50, 35), (36, 57), (40, 81), (60, 91), (82, 78), (76, 60), (54, 58), (38, 69)]
        draw_poly(draw, jitter_points(pts, rng, 2.3), width)
    elif digit == 7:
        pts = [(34, 28), (84, 28), (56, 92)]
        draw_poly(draw, jitter_points(pts, rng, 2.2), width)
        if variant == 2:
            draw_poly(draw, jitter_points([(47, 57), (70, 57)], rng, 1.6), max(5, width - 3))
    elif digit == 8:
        points = []
        for i in range(70):
            t = math.tau * i / 69
            x = 56 + math.sin(t) * (21 + rng.normal(0, 0.04))
            y = 57 + math.sin(2 * t) * (34 + rng.normal(0, 0.04))
            points.append((x, y))
        draw_poly(draw, jitter_points(points, rng, 1.1), width)
    elif digit == 9:
        pts = [(76, 86), (76, 45), (62, 25), (42, 28), (34, 49), (48, 66), (72, 60)]
        draw_poly(draw, jitter_points(pts, rng, 2.3), width)

    return augment_image(image, rng, angle=16)


def augment_image(image: Image.Image, rng: np.random.Generator, angle: float) -> Image.Image:
    image = image.rotate(float(rng.uniform(-angle, angle)), resample=Image.Resampling.BICUBIC, fillcolor=255)
    if rng.random() > 0.6:
        image = image.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.15, 0.55))))
    return image


def build_dataset() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    random.seed(SEED)
    fonts = find_fonts()
    if not fonts:
        raise RuntimeError("No .ttf fonts were found for synthetic training data.")

    xs: list[np.ndarray] = []
    ys: list[int] = []
    for digit in range(10):
        for index in range(SAMPLES_PER_DIGIT):
            if index % 5 in (0, 1, 2):
                image = render_stroke_digit(digit, rng)
            else:
                image = render_font_digit(digit, fonts, rng)
            xs.append(image_to_vector(image))
            ys.append(digit)

    x = np.stack(xs).astype(np.float32)
    y = np.asarray(ys, dtype=np.int64)
    order = rng.permutation(len(y))
    return x[order], y[order]


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def accuracy(params: dict[str, np.ndarray], x: np.ndarray, y: np.ndarray) -> float:
    logits = relu(x @ params["w1"] + params["b1"]) @ params["w2"] + params["b2"]
    pred = logits.argmax(axis=1)
    return float((pred == y).mean())


def train(x: np.ndarray, y: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    rng = np.random.default_rng(SEED + 1)
    split = int(len(y) * 0.86)
    x_train, x_val = x[:split], x[split:]
    y_train, y_val = y[:split], y[split:]

    params = {
        "w1": rng.normal(0, math.sqrt(2 / x.shape[1]), size=(x.shape[1], HIDDEN)).astype(np.float32),
        "b1": np.zeros(HIDDEN, dtype=np.float32),
        "w2": rng.normal(0, math.sqrt(2 / HIDDEN), size=(HIDDEN, 10)).astype(np.float32),
        "b2": np.zeros(10, dtype=np.float32),
    }

    for epoch in range(EPOCHS):
        order = rng.permutation(len(y_train))
        x_train = x_train[order]
        y_train = y_train[order]
        lr = LEARNING_RATE * (0.92 ** (epoch / 10))

        for start in range(0, len(y_train), BATCH_SIZE):
            xb = x_train[start : start + BATCH_SIZE]
            yb = y_train[start : start + BATCH_SIZE]

            z1 = xb @ params["w1"] + params["b1"]
            h1 = relu(z1)
            logits = h1 @ params["w2"] + params["b2"]
            probs = softmax(logits)
            probs[np.arange(len(yb)), yb] -= 1.0
            probs /= len(yb)

            dw2 = h1.T @ probs + WEIGHT_DECAY * params["w2"]
            db2 = probs.sum(axis=0)
            dh1 = probs @ params["w2"].T
            dz1 = dh1 * (z1 > 0)
            dw1 = xb.T @ dz1 + WEIGHT_DECAY * params["w1"]
            db1 = dz1.sum(axis=0)

            params["w2"] -= lr * dw2.astype(np.float32)
            params["b2"] -= lr * db2.astype(np.float32)
            params["w1"] -= lr * dw1.astype(np.float32)
            params["b1"] -= lr * db1.astype(np.float32)

    metrics = {
        "trainAccuracy": accuracy(params, x_train, y_train),
        "validationAccuracy": accuracy(params, x_val, y_val),
        "samples": float(len(y)),
    }
    return params, metrics


def rounded(values: np.ndarray, digits: int = 5) -> list[float]:
    return np.round(values.astype(np.float32), digits).reshape(-1).tolist()


def export_model(params: dict[str, np.ndarray], metrics: dict[str, float], elapsed: float) -> None:
    payload = {
        "type": "numpy-mlp",
        "inputSize": SIZE * SIZE,
        "hiddenSize": HIDDEN,
        "outputSize": 10,
        "normalization": "28x28 crop, center-of-mass, softened, l2",
        "training": {
            "samples": int(metrics["samples"]),
            "trainAccuracy": round(metrics["trainAccuracy"], 4),
            "validationAccuracy": round(metrics["validationAccuracy"], 4),
            "seconds": round(elapsed, 2),
            "seed": SEED,
        },
        "w1": rounded(params["w1"]),
        "b1": rounded(params["b1"]),
        "w2": rounded(params["w2"]),
        "b2": rounded(params["b2"]),
    }
    MODEL_PATH.write_text(
        "window.DIGIT_MODEL = "
        + json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        + ";\n",
        encoding="utf-8",
    )


def main() -> None:
    started = time.perf_counter()
    x, y = build_dataset()
    params, metrics = train(x, y)
    elapsed = time.perf_counter() - started
    export_model(params, metrics, elapsed)
    print(f"saved {MODEL_PATH}")
    print(
        "train accuracy: "
        f"{metrics['trainAccuracy']:.3f}, validation accuracy: {metrics['validationAccuracy']:.3f}, "
        f"samples: {int(metrics['samples'])}, seconds: {elapsed:.1f}"
    )


if __name__ == "__main__":
    main()
