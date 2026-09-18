import os
import re
import io
import shutil
import sqlite3
from datetime import datetime
import joblib
import pandas as pd
import streamlit as st
from docx import Document as DocxDocument
from pypdf import PdfReader
from PIL import Image
import pytesseract

try:
    import pymupdf
    _HAS_PYMUPDF = True
except ImportError:
    try:
        import fitz as pymupdf
        _HAS_PYMUPDF = True
    except ImportError:
        _HAS_PYMUPDF = False

_WIN_TESS = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if shutil.which("tesseract") is None and os.path.exists(_WIN_TESS):
    pytesseract.pytesseract.tesseract_cmd = _WIN_TESS

HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(HERE, "archive.db")

@st.cache_resource
def load_model():
    v = joblib.load(os.path.join(HERE, "vectorizer.joblib"))
    m = joblib.load(os.path.join(HERE, "model.joblib"))
    return v, m

vectorizer, model = load_model()

FULL = {"CS": "Computer Science", "IT": "Information Technology", "IS": "Information Systems"}
COLORS = {"CS": "#2563EB", "IT": "#0E9C99", "IS": "#F2A516"}

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def ocr_image_bytes(data):
    return pytesseract.image_to_string(Image.open(io.BytesIO(data)))

def ocr_pdf_bytes(data):
    out = ""
    doc = pymupdf.open(stream=data, filetype="pdf")
    for page in doc:
        pix = page.get_pixmap(dpi=300)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        out += pytesseract.image_to_string(img) + "\n"
    return out

def extract_text(uploaded_file):
    name = uploaded_file.name.lower()
    data = uploaded_file.read()
    try:
        if name.endswith(".txt"):
            return data.decode("utf-8", errors="ignore")
        if name.endswith(".docx"):
            d = DocxDocument(io.BytesIO(data))
            return "\n".join(p.text for p in d.paragraphs)
        if name.endswith((".png", ".jpg", ".jpeg")):
            with st.spinner("Reading image with OCR..."):
                return ocr_image_bytes(data)
        if name.endswith(".pdf"):
            reader = PdfReader(io.BytesIO(data))
            text = "\n".join((pg.extract_text() or "") for pg in reader.pages)
            if len(text.strip()) < 20:
                if _HAS_PYMUPDF:
                    with st.spinner("Scanned PDF detected - running OCR, please wait..."):
                        text = ocr_pdf_bytes(data)
                else:
                    st.warning("This looks like a scanned PDF, but PyMuPDF is not installed to OCR it.")
            return text
    except pytesseract.TesseractNotFoundError:
        st.error("Tesseract OCR is not installed. Please install it to read scanned files.")
    except Exception as e:
        st.error(f"Could not read that file: {e}")
    return ""

def db():
    return sqlite3.connect(DB_PATH)

def init_db():
    with db() as con:
        con.execute(
            "CREATE TABLE IF NOT EXISTS documents("
            "id INTEGER PRIMARY KEY AUTOINCREMENT,"
            "filename TEXT, programme TEXT, snippet TEXT, created TEXT)"
        )

init_db()

def add_doc(filename, programme, snippet):
    with db() as con:
        con.execute(
            "INSERT INTO documents(filename, programme, snippet, created) VALUES (?,?,?,?)",
            (filename, programme, snippet, datetime.now().strftime("%Y-%m-%d %H:%M")),
        )

def get_docs(programme=None):
    with db() as con:
        if programme and programme != "All":
            cur = con.execute(
                "SELECT filename, programme, created FROM documents WHERE programme=? ORDER BY id DESC",
                (programme,),
            )
        else:
            cur = con.execute("SELECT filename, programme, created FROM documents ORDER BY id DESC")
        return cur.fetchall()

def counts():
    with db() as con:
        cur = con.execute("SELECT programme, COUNT(*) FROM documents GROUP BY programme")
        return dict(cur.fetchall())

def clear_docs():
    with db() as con:
        con.execute("DELETE FROM documents")

st.set_page_config(page_title="Academic Document Classifier", page_icon="\U0001F4C4", layout="centered")

logo_path = os.path.join(HERE, "logo.png")
h1, h2 = st.columns([1, 6])
with h1:
    if os.path.exists(logo_path):
        st.image(logo_path, width=84)
with h2:
    st.title("Academic Document Classifier")
    st.caption("Universiti Teknologi PETRONAS  \u00b7  CS / IT / IS")

tab1, tab2 = st.tabs(["\U0001F50E Classify", "\U0001F5C2\uFE0F Archive"])

with tab1:
    st.write("Upload a document (PDF, Word, image or text) or paste text. Scanned files are read with OCR.")
    uploaded = st.file_uploader("Upload a document", type=["pdf", "docx", "txt", "png", "jpg", "jpeg"])
    pasted = st.text_area("\u2026or paste text here", height=140,
                          placeholder="Paste or type the document text\u2026")

    if st.button("Classify", type="primary"):
        text = extract_text(uploaded) if uploaded is not None else pasted
        if not text.strip():
            st.warning("No readable text found. Try another file, or paste the text instead.")
            st.session_state.pop("last", None)
        else:
            X = vectorizer.transform([clean_text(text)])
            pred = model.predict(X)[0]
            scores = model.decision_function(X)[0]
            st.session_state["last"] = {
                "filename": uploaded.name if uploaded is not None else "pasted_text",
                "programme": pred,
                "snippet": " ".join(text.split())[:300],
                "scores": [float(s) for s in scores],
                "classes": list(model.classes_),
            }

    if "last" in st.session_state:
        r = st.session_state["last"]
        pred = r["programme"]
        st.markdown(
            f"<div style='padding:14px 18px;border-radius:12px;background:{COLORS[pred]};"
            f"color:white;font-size:20px;font-weight:700;text-align:center'>"
            f"Predicted programme: {pred} - {FULL[pred]}</div>",
            unsafe_allow_html=True,
        )
        st.caption("Model confidence scores (higher = more likely):")
        st.bar_chart(pd.DataFrame({"score": r["scores"]}, index=r["classes"]))

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("\U0001F4BE Save to archive"):
                add_doc(r["filename"], r["programme"], r["snippet"])
                st.success(f"Saved '{r['filename']}' under {pred}.")
        with col_b:
            with st.expander("Show extracted text snippet"):
                st.write(r["snippet"])

with tab2:
    st.subheader("Document Archive")
    c = counts()
    m1, m2, m3 = st.columns(3)
    m1.metric("CS", c.get("CS", 0))
    m2.metric("IT", c.get("IT", 0))
    m3.metric("IS", c.get("IS", 0))

    choice = st.selectbox("Filter by programme", ["All", "CS", "IT", "IS"])
    rows = get_docs(choice)
    if rows:
        st.dataframe(
            pd.DataFrame(rows, columns=["File", "Programme", "Saved"]),
            use_container_width=True, hide_index=True,
        )
        if st.button("Clear archive"):
            clear_docs()
            st.rerun()
    else:
        st.info("No documents saved yet. Classify a document, then click 'Save to archive'.")