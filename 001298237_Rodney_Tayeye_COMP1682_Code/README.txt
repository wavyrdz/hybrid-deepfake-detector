README - Hybrid Deepfake Detection System
Rodney Tayeye | 001298237 | University of Greenwich | COMP1682

PROJECT OVERVIEW
A hybrid deepfake detection web application that analyses uploaded images using four analytical modules - Visual Heuristic Analysis, Error Level Analysis (ELA), Metadata Analysis, and Frequency Domain Analysis - and classifies them as Real, Fake, or Unsure.


Project Structure

COMP-1682/
├── app/
│   ├── uploads/          ← uploaded images stored here
│   └── main.py           ← FastAPI application entry point
├── batch/
│   └── batch_evaluate.py ← batch evaluation script
└── core/
    ├── forensics/
    │   ├── ela.py         ← Error Level Analysis module
    │   ├── frequency.py   ← Frequency Domain Analysis module
    │   └── metadata.py    ← Metadata Analysis module
    ├── ml/
    │   └── predict.py     ← Visual Heuristic module
    └── aggregate.py       ← Score Aggregation module


Requirements

Python 3.9 or higher
pip


Installation
Step 1 — Install dependencies:
pip install fastapi uvicorn pillow numpy opencv-python
Step 2 — Navigate to the project root:
cd COMP-1682
Step 3 — Run the application:
uvicorn app.main:app --reload
Step 4 — Open your browser and go to:
http://127.0.0.1:8000



Using the System

Click Choose File and select an image (JPG, PNG, WEBP supported)
Click Check Image
The system will analyse the image and return a classification of Real, Fake, or Unsure along with supporting evidence from each module



Running the Batch Evaluation
To evaluate the system across a dataset of images:
Step 1 — Create the test folders:
mkdir -p test_images/real
mkdir -p test_images/fake
Step 2 — Add images to the folders:

Place real images in test_images/real/
Place fake images in test_images/fake/

Step 3 — Run the batch script:
python batch/batch_evaluate.py
Step 4 — View results:
Results are saved to evaluation_results.csv in the project root

Supported Image Formats
JPG, JPEG, PNG, WEBP, AVIF



Notes

The system runs locally and does not require an internet connection
No GPU or special hardware required
The visual heuristic module is heuristic-based and does not use a trained machine learning model

