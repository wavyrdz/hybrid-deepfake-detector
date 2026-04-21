import os
import numpy as np
from PIL import Image, ImageChops, ImageEnhance


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def generate_ela(image_path: str, output_dir: str = "outputs/ela", quality: int = 90) -> dict:
    os.makedirs(output_dir, exist_ok=True)

    original = Image.open(image_path).convert("RGB")

    temp_jpeg_path = os.path.join(output_dir, "_temp_recompressed.jpg")
    original.save(temp_jpeg_path, format="JPEG", quality=quality)

    recompressed = Image.open(temp_jpeg_path).convert("RGB")
    diff = ImageChops.difference(original, recompressed)

    extrema = diff.getextrema()
    max_diff = max(ex[1] for ex in extrema) if extrema else 1
    if max_diff == 0:
        max_diff = 1

    scale = 255.0 / max_diff
    enhanced = ImageEnhance.Brightness(diff).enhance(scale)

    base_name = os.path.splitext(os.path.basename(image_path))[0]
    ela_path = os.path.join(output_dir, f"{base_name}_ela_q{quality}.png")
    enhanced.save(ela_path, format="PNG")

    gray = enhanced.convert("L")
    pixels = np.array(gray).astype(np.float32)

    mean_val = float(np.mean(pixels)) if pixels.size else 0.0
    std_val = float(np.std(pixels)) if pixels.size else 0.0

    # Keep ELA moderate, not overpowering
    ela_score = _clamp((mean_val * 0.7 + std_val * 1.3) / 255.0)

    try:
        os.remove(temp_jpeg_path)
    except OSError:
        pass

    return {
        "ela_path": ela_path,
        "ela_score": round(float(ela_score), 4),
        "quality": int(quality),
    }