import os
import csv

from core.ml.predict import predict_image_score
from core.forensics.ela import generate_ela
from core.forensics.metadata import analyse_metadata
from core.forensics.frequency import analyse_frequency
from core.aggregate import fuse_scores


# Folders for testing
REAL_DIR = "test_images/real"
FAKE_DIR = "test_images/fake"

# Output file
OUTPUT_CSV = "evaluation_results.csv"


def evaluate_image(image_path: str, actual_label: str) -> dict:
    """
    Runs the full system on one image and compares prediction to ground truth.
    """

    ml = predict_image_score(image_path)
    ela = generate_ela(image_path, quality=90)
    meta = analyse_metadata(image_path)
    freq = analyse_frequency(image_path)

    fused = fuse_scores(
        ml_prob=ml["pseudo_fake_prob"],
        ela_score=ela["ela_score"],
        metadata_score=meta["metadata_score"],
        frequency_score=freq["frequency_score"],
    )

    predicted = fused["verdict"]

    correct = (
        (actual_label == "real" and predicted == "Real")
        or (actual_label == "fake" and predicted == "Fake")
    )

    return {
        "filename": os.path.basename(image_path),
        "actual_label": actual_label,
        "predicted_verdict": predicted,
        "correct": correct,
        "fused_score": fused["fused_score"],
        "confidence": fused["confidence"],
        "ml_score": fused["components"]["ml_prob"],
        "ela_score": fused["components"]["ela_score"],
        "metadata_score": fused["components"]["metadata_score"],
        "frequency_score": fused["components"]["frequency_score"],
    }


def collect_images(folder: str):
    """
    Collects valid image files from a folder.
    """
    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".avif"}
    paths = []

    if not os.path.exists(folder):
        return paths

    for name in os.listdir(folder):
        ext = os.path.splitext(name)[1].lower()
        if ext in valid_exts:
            paths.append(os.path.join(folder, name))

    return sorted(paths)


def main():
    rows = []

    # Process real images
    for path in collect_images(REAL_DIR):
        rows.append(evaluate_image(path, "real"))

    # Process fake images
    for path in collect_images(FAKE_DIR):
        rows.append(evaluate_image(path, "fake"))

    # Save results to CSV
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "filename",
                "actual_label",
                "predicted_verdict",
                "correct",
                "fused_score",
                "confidence",
                "ml_score",
                "ela_score",
                "metadata_score",
                "frequency_score",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    # Summary statistics
    total = len(rows)
    correct = sum(1 for r in rows if r["correct"])
    accuracy = (correct / total * 100) if total else 0.0

    print(f"\nSaved results to: {OUTPUT_CSV}")
    print(f"Total images: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Accuracy: {accuracy:.2f}%")

    # Class breakdown
    real_total = sum(1 for r in rows if r["actual_label"] == "real")
    fake_total = sum(1 for r in rows if r["actual_label"] == "fake")

    real_correct = sum(
        1 for r in rows if r["actual_label"] == "real" and r["predicted_verdict"] == "Real"
    )
    fake_correct = sum(
        1 for r in rows if r["actual_label"] == "fake" and r["predicted_verdict"] == "Fake"
    )

    if real_total:
        print(f"Real accuracy: {real_correct / real_total * 100:.2f}%")

    if fake_total:
        print(f"Fake accuracy: {fake_correct / fake_total * 100:.2f}%")


if __name__ == "__main__":
    main()