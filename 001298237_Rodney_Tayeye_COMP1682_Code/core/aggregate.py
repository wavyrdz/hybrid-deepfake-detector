def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def fuse_scores(
    ml_prob: float,
    ela_score: float,
    metadata_score: float,
    frequency_score: float,
) -> dict:
    """
    Hybrid fusion tuned to reduce fake images being missed.
    """

    ml_prob = _clamp(float(ml_prob))
    ela_score = _clamp(float(ela_score))
    metadata_score = _clamp(float(metadata_score))
    frequency_score = _clamp(float(frequency_score))

    ela_scaled = _clamp(ela_score * 2.6)

    # Stronger weighting toward suspicious visual signals
    w_ml = 0.42
    w_ela = 0.18
    w_meta = 0.20
    w_freq = 0.20

    fused = (
        (w_ml * ml_prob)
        + (w_ela * ela_scaled)
        + (w_meta * metadata_score)
        + (w_freq * frequency_score)
    )
    fused = _clamp(fused)

    # Pattern boosts
    if metadata_score >= 0.55 and ml_prob >= 0.28:
        fused = _clamp(fused + 0.12)

    if frequency_score >= 0.30 and ml_prob >= 0.30:
        fused = _clamp(fused + 0.10)

    if metadata_score >= 0.50 and frequency_score >= 0.25:
        fused = _clamp(fused + 0.08)

    # Slightly stricter thresholds
    if fused >= 0.56:
        verdict = "Fake"
        explanation = "The image shows strong suspicious patterns across the hybrid checks."
    elif fused >= 0.34:
        verdict = "Unsure"
        explanation = "The image shows some suspicious patterns, so the result is uncertain."
    else:
        verdict = "Real"
        explanation = "The image shows relatively low suspicious activity across the hybrid checks."

    confidence = _clamp(abs(fused - 0.5) * 2.0)

    return {
        "verdict": verdict,
        "fused_score": round(float(fused), 3),
        "confidence": round(float(confidence), 3),
        "components": {
            "ml_prob": round(ml_prob, 3),
            "ela_score": round(ela_score, 4),
            "ela_scaled": round(ela_scaled, 3),
            "metadata_score": round(metadata_score, 3),
            "frequency_score": round(frequency_score, 3),
        },
        "weights": {
            "ml": w_ml,
            "ela": w_ela,
            "meta": w_meta,
            "freq": w_freq,
        },
        "explanation": explanation,
    }