import numpy as np
from PIL import Image


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def analyse_frequency(image_path: str) -> dict:
    """
    Simple frequency-domain analysis.
    Higher score = more suspicious.

    This checks whether the image has an unusual balance of
    low-frequency vs high-frequency energy.
    """

    img = Image.open(image_path).convert("L")
    img = img.resize((256, 256))
    arr = np.array(img).astype(np.float32)

    fft = np.fft.fft2(arr)
    fft_shift = np.fft.fftshift(fft)
    magnitude = np.log1p(np.abs(fft_shift))

    h, w = magnitude.shape
    cy, cx = h // 2, w // 2

    y, x = np.ogrid[:h, :w]
    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)

    low_mask = dist <= 20
    mid_mask = (dist > 20) & (dist <= 60)
    high_mask = dist > 60

    low_energy = float(np.mean(magnitude[low_mask]))
    mid_energy = float(np.mean(magnitude[mid_mask]))
    high_energy = float(np.mean(magnitude[high_mask]))

    findings = []
    score = 0.0

    high_low_ratio = high_energy / (low_energy + 1e-6)
    mid_low_ratio = mid_energy / (low_energy + 1e-6)

    if high_low_ratio < 0.16:
        score += 0.30
        findings.append("low high-frequency energy")
    elif high_low_ratio < 0.22:
        score += 0.18
        findings.append("reduced high-frequency energy")

    if mid_low_ratio < 0.42:
        score += 0.22
        findings.append("reduced mid-frequency texture balance")
    elif mid_low_ratio > 0.75:
        score += 0.12
        findings.append("unusual mid-frequency emphasis")

    mag_std = float(np.std(magnitude))
    if mag_std < 0.55:
        score += 0.20
        findings.append("over-smooth frequency distribution")

    score = _clamp(score)

    return {
        "frequency_score": round(score, 3),
        "frequency_components": {
            "low_energy": round(low_energy, 4),
            "mid_energy": round(mid_energy, 4),
            "high_energy": round(high_energy, 4),
            "high_low_ratio": round(high_low_ratio, 4),
            "mid_low_ratio": round(mid_low_ratio, 4),
            "mag_std": round(mag_std, 4),
        },
        "findings": findings if findings else ["No strong frequency anomalies detected."],
    }