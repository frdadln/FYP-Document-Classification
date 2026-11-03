# Intelligent Document Classification for Academic Archive Management

Final Year Project, Bachelor of Information Technology (Hons), Universiti Teknologi PETRONAS.

A content-based classifier that reads an academic document and sorts it into one of three UTP programmes: **Computer Science (CS)**, **Information Technology (IT)** or **Information Systems (IS)**. Text is cleaned, converted into TF-IDF features and classified with a linear Support Vector Machine (SVM), selected after comparing four models with 5-fold cross-validation. The model is served through a Streamlit web prototype for archive management.

## Features

- Upload PDF, Word (.docx), text or image (PNG/JPG) files
- Automatic OCR (Tesseract) for scanned PDFs and images
- Programme prediction (CS / IT / IS) with a confidence score per programme
- "Other" category for out-of-scope documents (top confidence below 40%)
- Multi-course prediction (every programme at 30% or above is listed)
- Rule-based document-type detection (Final Exam, Test / Quiz, Assignment, Lecture Notes, Report)
- Duplicate detection using a SHA-256 fingerprint of the document's cleaned text
- SQLite archive, filterable by programme, document type, year and month
- Password-protected administrator dashboard with archive statistics

## Project files

| File | Purpose | Dissertation |
| --- | --- | --- |
| `dataset.csv` | 120 labelled items, 40 each for CS, IT and IS | Table 4.1 |
| `preprocess.py` | Loads and cleans the data and builds the TF-IDF matrix | Section 3.4–3.5 |
| `train.py` | Trains Naive Bayes and SVM on a 75/25 split and shows sample predictions | Section 3.6 |
| `compare_models.py` | 5-fold cross-validation of Naive Bayes, SVM, Logistic Regression and Random Forest | Table 4.2 |
| `evaluate.py` | Per-class precision, recall and F1, and confusion matrices, on the 75/25 test split | Table 4.3, Figure 4.1 |
| `save_model.py` | Retrains the final SVM on all data and saves `model.joblib` and `vectorizer.joblib` | Section 3.8 |
| `app.py` | Streamlit prototype: Classify, Archive and Admin Dashboard tabs | Section 3.9–3.10 |
| `run.bat` | Windows one-click launcher: installs requirements and starts the app | |

## How to run

1. Install **Python 3.11 or newer**.
2. For OCR, install **Tesseract OCR** separately (it is not a Python package). On Windows, use the installer and keep the default location `C:\Program Files\Tesseract-OCR`, which the app checks automatically. Everything except OCR works without it.
3. Install the Python libraries:

   ```
   pip install -r requirements.txt
   ```

4. Start the app:

   ```
   python -m streamlit run app.py
   ```

   On Windows you can double-click `run.bat` instead.

To reproduce the results:

```
python compare_models.py   # Table 4.2: 5-fold cross-validation of the four models
python evaluate.py         # Table 4.3 and the confusion matrices
```

All experiments use fixed random seeds (`random_state=42`), so results are reproducible.

## Results

| Model | 5-fold CV mean accuracy |
| --- | --- |
| **SVM (LinearSVC)** | **97.50%** |
| Logistic Regression | 93.33% |
| Naive Bayes | 86.67% |
| Random Forest | 81.67% |

On the held-out 75/25 test split, the SVM classified 28 of 30 items correctly (93% accuracy).

## Limitations

The dataset is small and partly synthetic: each item is a short exam-question or report-style text built around topics from each programme. The reported accuracy is therefore an optimistic estimate of performance on real, full-length documents. Retraining on a larger set of real UTP documents is the main item of future work.

The administrator password is set in `app.py` (`ADMIN_PASSWORD`) and is intended for the prototype only.
