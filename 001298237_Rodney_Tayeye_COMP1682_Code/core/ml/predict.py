from PIL import Image, ImageStat, ImageFilter
import numpy as np


COMMON_GENERATED_SIZES = {
    (1024, 1024),
    (1024, 1536),
    (1536, 1024),
    (768, 576),
    (576, 768),
    (2048, 2048),
}


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def predict_image_score(image_path: str) -> dict:
    """
    Prototype visual suspiciousness score.
    This is heuristic-based and not a trained CNN.
    """

    img = Image.open(image_path).convert("RGB")
    width, height = img.size

    np_img = np.array(img).astype(np.float32)
    gray_img = img.convert("L")
    gray = np.array(gray_img).astype(np.float32)

    score = 0.22
    reasons = []

    # 1. Common generated/exported image sizes
    if (width, height) in COMMON_GENERATED_SIZES:
        score += 0.18
        reasons.append("common generated/exported image dimensions")

    # 2. Small or medium export sizes are common in AI/web outputs
    if max(width, height) <= 1600:
        score += 0.08
        reasons.append("small to medium export resolution")

    # 3. Edge structure
    edge_img = gray_img.filter(ImageFilter.FIND_EDGES)
    edge_stats = ImageStat.Stat(edge_img)
    edge_mean = float(edge_stats.mean[0])
    edge_var = float(edge_stats.var[0])

    if edge_var < 420:
        score += 0.18
        reasons.append("smooth edge structure")
    elif edge_var < 650:
        score += 0.08
        reasons.append("moderately smooth edge structure")

    if edge_mean < 7.2:
        score += 0.10
        reasons.append("reduced edge complexity")

    # 4. High-frequency texture residual
    blur_img = gray_img.filter(ImageFilter.GaussianBlur(radius=2))
    blur = np.array(blur_img).astype(np.float32)
    residual = gray - blur
    residual_std = float(np.std(residual))

    if residual_std < 5.5:
        score += 0.20
        reasons.append("limited natural micro-texture")
    elif residual_std < 7.0:
        score += 0.10
        reasons.append("reduced micro-texture")

    # 5. Bright polished presentation
    rgb_stats = ImageStat.Stat(img)
    brightness = float(sum(rgb_stats.mean) / 3.0)

    if brightness > 145:
        score += 0.10
        reasons.append("bright polished rendering")
    elif brightness < 55:
        score += 0.06
        reasons.append("extremely dark stylised rendering")

    # 6. Channel balance / stylised control
    channel_means = rgb_stats.mean
    channel_spread = float(max(channel_means) - min(channel_means))

    if channel_spread > 60:
        score += 0.08
        reasons.append("strong stylised colour separation")
    elif channel_spread < 6:
        score += 0.08
        reasons.append("over-even channel balance")

    # 7. Strong portrait-style AI/web crops
    ratio = width / height if height else 1.0
    if abs(ratio - (2 / 3)) < 0.03 or abs(ratio - (3 / 2)) < 0.03:
        score += 0.06
        reasons.append("common portrait/landscape generation ratio")

    # 8. Reduction for large, natural, wide photographic images
    if width >= 1800 and height >= 1300:
        score -= 0.10
        reasons.append("large photo-like source dimensions")

    score = _clamp(score)

    return {
        "pseudo_fake_prob": round(score, 3),
        "note": "Prototype visual suspiciousness score based on image heuristics, not a trained CNN.",
        "ml_reasons": reasons,
    }