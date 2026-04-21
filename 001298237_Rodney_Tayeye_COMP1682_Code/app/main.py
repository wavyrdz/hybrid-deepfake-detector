import os
import uuid
import base64
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse

from core.ml.predict import predict_image_score
from core.forensics.ela import generate_ela
from core.forensics.metadata import analyse_metadata
from core.forensics.frequency import analyse_frequency
from core.aggregate import fuse_scores

app = FastAPI(title="Deepfake Checker")

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


def _img_to_base64_png(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _get_result_colour(verdict: str) -> str:
    if verdict == "Fake":
        return "#d93025"
    elif verdict == "Unsure":
        return "#f9ab00"
    return "#188038"


def _build_risk_flags(meta: dict, ml: dict, freq: dict) -> list[str]:
    flags = []

    # Metadata-based flags
    for item in meta.get("findings", []):
        text = item.lower()
        if "no exif" in text:
            flags.append("Missing EXIF")
        elif "webp" in text:
            flags.append("WEBP export format")
        elif "generated/exported resolution" in text or "generated size" in text:
            flags.append("Common generated size")

    # ML-based flags
    for item in ml.get("ml_reasons", []):
        text = item.lower()
        if "smooth edge" in text:
            flags.append("Smooth edge structure")
        elif "micro-texture" in text:
            flags.append("Low micro-texture")
        elif "bright polished" in text:
            flags.append("Polished lighting")
        elif "colour separation" in text:
            flags.append("Stylised colour balance")

    # Frequency-based flags
    for item in freq.get("findings", []):
        text = item.lower()
        if "low high-frequency energy" in text:
            flags.append("Low high-frequency energy")
        elif "mid-frequency" in text:
            flags.append("Reduced texture balance")
        elif "over-smooth frequency" in text:
            flags.append("Smooth frequency profile")

    unique_flags = []
    for flag in flags:
        if flag not in unique_flags:
            unique_flags.append(flag)

    return unique_flags[:8]


@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <html>
    <head>
        <title>Deepfake Checker</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                max-width: 1000px;
                margin: 40px auto;
                padding: 20px;
                background-color: #f7f7f7;
                color: #222;
            }
            .box {
                background: white;
                padding: 25px;
                border-radius: 14px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.08);
                margin-bottom: 20px;
            }
            h1, h2 {
                color: #111;
                margin-top: 0;
            }
            p {
                line-height: 1.6;
            }
            .btn {
                background: #111;
                color: white;
                border: none;
                padding: 12px 20px;
                border-radius: 8px;
                cursor: pointer;
                margin-top: 10px;
                font-size: 15px;
            }
            .btn:hover {
                background: #333;
            }
            input[type="file"] {
                font-size: 15px;
            }
        </style>
    </head>
    <body>
        <div class="box">
            <h1>Deepfake Checker</h1>
            <p>Upload an image and the system will estimate whether it looks real, fake, or unsure.</p>

            <form action="/analyse" enctype="multipart/form-data" method="post">
                <input name="file" type="file" accept="image/*" required>
                <br><br>
                <button class="btn" type="submit">Check Image</button>
            </form>
        </div>
    </body>
    </html>
    """


@app.post("/analyse", response_class=HTMLResponse)
async def analyse(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename)[1] or ".jpg"
    filename = f"{uuid.uuid4()}{ext}"
    file_path = os.path.join(UPLOAD_DIR, filename)

    contents = await file.read()
    with open(file_path, "wb") as f:
        f.write(contents)

    ml = predict_image_score(file_path)
    ela = generate_ela(file_path, quality=90)
    meta = analyse_metadata(file_path)
    freq = analyse_frequency(file_path)

    fused = fuse_scores(
        ml_prob=ml["pseudo_fake_prob"],
        ela_score=ela["ela_score"],
        metadata_score=meta["metadata_score"],
        frequency_score=freq["frequency_score"],
    )

    ela_b64 = _img_to_base64_png(ela["ela_path"])
    findings_html = "".join(f"<li>{x}</li>" for x in meta["findings"])
    result_colour = _get_result_colour(fused["verdict"])
    score_percent = int(fused["fused_score"] * 100)

    risk_flags = _build_risk_flags(meta, ml, freq)
    risk_flags_html = "".join(
        [f'<span class="flag">{x}</span>' for x in risk_flags]
    ) or "<span>No major flags</span>"

    return f"""
    <html>
    <head>
        <title>Deepfake Checker - Result</title>
        <style>
            body {{
                font-family: Arial, sans-serif;
                max-width: 1100px;
                margin: 40px auto;
                padding: 20px;
                background-color: #f7f7f7;
                color: #222;
            }}
            .box {{
                background: white;
                padding: 25px;
                border-radius: 14px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.08);
                margin-bottom: 20px;
            }}
            h1, h2, h3 {{
                color: #111;
                margin-top: 0;
            }}
            p {{
                line-height: 1.6;
            }}
            .result {{
                font-size: 28px;
                font-weight: bold;
                color: {result_colour};
                margin-bottom: 8px;
            }}
            .score-text {{
                font-size: 18px;
                margin-bottom: 12px;
            }}
            .progress-bar {{
                width: 100%;
                height: 22px;
                background: #e5e5e5;
                border-radius: 20px;
                overflow: hidden;
                margin: 15px 0 10px 0;
            }}
            .progress-fill {{
                height: 100%;
                width: {score_percent}%;
                background: {result_colour};
                border-radius: 20px;
                transition: width 0.4s ease;
            }}
            .score-label {{
                font-size: 14px;
                color: #555;
            }}
            .two-col {{
                display: flex;
                gap: 20px;
                align-items: flex-start;
                flex-wrap: wrap;
            }}
            .col {{
                flex: 1;
                min-width: 320px;
            }}
            img {{
                width: 100%;
                border-radius: 10px;
                border: 1px solid #ccc;
            }}
            ul {{
                padding-left: 20px;
                line-height: 1.7;
            }}
            .small-card {{
                background: #fafafa;
                border: 1px solid #e3e3e3;
                border-radius: 10px;
                padding: 16px;
                margin-top: 10px;
            }}
            .tag {{
                display: inline-block;
                padding: 6px 12px;
                border-radius: 20px;
                color: white;
                background: {result_colour};
                font-size: 14px;
                font-weight: bold;
                margin-bottom: 10px;
            }}
            .flag {{
                display: inline-block;
                background: #f1f3f4;
                border: 1px solid #dadce0;
                color: #222;
                padding: 6px 10px;
                border-radius: 999px;
                margin: 4px 6px 4px 0;
                font-size: 13px;
                font-weight: bold;
            }}
            a {{
                text-decoration: none;
                color: #0056b3;
                font-weight: bold;
            }}
            .component-list li {{
                margin-bottom: 6px;
            }}
        </style>
    </head>
    <body>

        <div class="box">
            <h1>Result</h1>
            <div class="tag">{fused['verdict']}</div>
            <div class="result">Final Result: {fused['verdict']}</div>
            <div class="score-text"><b>Overall Score:</b> {fused['fused_score']}</div>

            <div class="progress-bar">
                <div class="progress-fill"></div>
            </div>
            <div class="score-label">{score_percent}% suspicious</div>

            <p><b>Confidence:</b> {fused['confidence']}</p>
            <p><b>What this means:</b> {fused['explanation']}</p>
            <p><b>Risk flags:</b></p>
            <div>{risk_flags_html}</div>
        </div>

        <div class="box">
            <h2>System Checks</h2>
            <ul class="component-list">
                <li><b>Model score:</b> {fused['components']['ml_prob']}</li>
                <li><b>ELA score:</b> {fused['components']['ela_score']}</li>
                <li><b>Scaled ELA contribution:</b> {fused['components']['ela_scaled']}</li>
                <li><b>Metadata score:</b> {fused['components']['metadata_score']}</li>
                <li><b>Frequency score:</b> {fused['components']['frequency_score']}</li>
            </ul>
        </div>

        <div class="box">
            <h2>Image Analysis</h2>
            <div class="two-col">
                <div class="col">
                    <h3>ELA Image</h3>
                    <p><b>Quality:</b> {ela['quality']}</p>
                    <p><b>ELA score:</b> {ela['ela_score']}</p>
                    <img src="data:image/png;base64,{ela_b64}">
                </div>

                <div class="col">
                    <h3>File Information</h3>
                    <div class="small-card">
                        <p><b>Format:</b> {meta['format']}</p>
                        <p><b>Image size:</b> {meta['width']} x {meta['height']}</p>
                        <p><b>Extra file data found:</b> {meta['exif_found']}</p>
                        <p><b>Metadata score:</b> {meta['metadata_score']}</p>
                    </div>

                    <div class="small-card">
                        <p><b>Findings:</b></p>
                        <ul>{findings_html}</ul>
                    </div>

                    <div class="small-card">
                        <p><b>EXIF keys:</b></p>
                        <p>{", ".join(meta["exif_keys"]) if meta["exif_keys"] else "None"}</p>
                    </div>

                    <div class="small-card">
                        <p><b>Frequency findings:</b></p>
                        <p>{", ".join(freq['findings']) if freq['findings'] else "No strong frequency anomalies detected."}</p>
                    </div>
                </div>
            </div>
        </div>

        <div class="box">
            <p><b>Model note:</b> {ml['note']}</p>
            <p><b>Model reasons:</b> {", ".join(ml['ml_reasons']) if ml['ml_reasons'] else "No strong visual anomalies detected."}</p>
            <p><a href="/">Check another image</a></p>
        </div>

    </body>
    </html>
    """