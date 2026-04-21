from PIL import Image
from PIL.ExifTags import TAGS


COMMON_GENERATED_SIZES = {
    (1024, 1024),
    (1024, 1536),
    (1536, 1024),
    (768, 576),
    (576, 768),
    (2048, 2048),
}


def _get_exif_dict(img: Image.Image) -> dict:
    exif = {}
    try:
        raw = img.getexif()
        if raw:
            for k, v in raw.items():
                tag = TAGS.get(k, str(k))
                exif[tag] = v
    except Exception:
        pass
    return exif


def analyse_metadata(image_path: str) -> dict:
    """
    More dataset-aware metadata analysis.
    Higher score = more suspicious.
    """

    findings = []
    suspicious_points = 0.0
    max_points = 1.0

    img = Image.open(image_path)
    fmt = (img.format or "").upper()
    width, height = img.size
    exif = _get_exif_dict(img)

    # 1. JPEG with no EXIF
    if fmt in {"JPEG", "JPG"} and not exif:
        suspicious_points += 0.18
        findings.append("JPEG image has no EXIF metadata.")

    # 2. WEBP alone is not suspicious
    if fmt == "WEBP":
        findings.append("WEBP format detected (common on the web).")

    # 3. WEBP + no EXIF
    if fmt == "WEBP" and not exif:
        suspicious_points += 0.28
        findings.append("WEBP image has no EXIF metadata.")

    # 4. Common generated/exported sizes
    if (width, height) in COMMON_GENERATED_SIZES:
        suspicious_points += 0.18
        findings.append("Image uses a common generated/exported resolution.")

    # 5. Strong combined pattern: WEBP + no EXIF + common AI size
    if fmt == "WEBP" and not exif and (width, height) in COMMON_GENERATED_SIZES:
        suspicious_points += 0.24
        findings.append("WEBP + no EXIF + common generated size pattern detected.")

    # 6. Editing software
    software = str(exif.get("Software", "")).lower()
    if any(x in software for x in ["photoshop", "gimp", "snapseed", "lightroom", "adobe", "canva", "midjourney"]):
        suspicious_points += 0.22
        findings.append(f"Editing or generation software found in metadata: {exif.get('Software')}")

    # 7. Timestamp mismatch
    dt_original = exif.get("DateTimeOriginal")
    dt_modified = exif.get("DateTime")
    if dt_original and dt_modified and dt_original != dt_modified:
        suspicious_points += 0.12
        findings.append("Metadata timestamps do not match.")

    # 8. Missing camera info on JPEG with EXIF
    make = exif.get("Make")
    model = exif.get("Model")
    if fmt in {"JPEG", "JPG"} and exif and not (make and model):
        suspicious_points += 0.10
        findings.append("Camera Make/Model missing from JPEG metadata.")

    if exif:
        findings.append("Some metadata is present.")
    else:
        findings.append("No useful EXIF metadata found.")

    score = min(1.0, suspicious_points / max_points)

    return {
        "format": fmt,
        "width": width,
        "height": height,
        "exif_found": bool(exif),
        "exif_keys": sorted(list(exif.keys()))[:25],
        "metadata_score": round(float(score), 3),
        "findings": findings if findings else ["No strong metadata anomalies detected."],
    }