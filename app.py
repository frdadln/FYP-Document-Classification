import os
import re
import io
import math
import shutil
import base64
import hashlib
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

OTHER_THRESHOLD = 0.40
MULTI_THRESHOLD = 0.30
# Administrator password for the dashboard tab. Set to "" to remove the gate.
ADMIN_PASSWORD = "admin"

FULL = {"CS": "Computer Science", "IT": "Information Technology",
        "IS": "Information Systems", "Other": "Other / Not CS, IT or IS"}
COLORS = {"CS": "#3B82F6", "IT": "#10B4AC", "IS": "#F2A516", "Other": "#6B7280"}
EMOJI = {"CS": "\U0001F4BB", "IT": "\U0001F310", "IS": "\U0001F4CA", "Other": "\U0001F4C4"}

DOC_TYPES = ["Final Exam", "Test / Quiz", "Assignment", "Lecture Notes", "Report", "Other"]
TYPE_EMOJI = {"Final Exam": "\U0001F4DD", "Test / Quiz": "\u270F\uFE0F", "Assignment": "\U0001F4C4",
              "Lecture Notes": "\U0001F4DA", "Report": "\U0001F4D1", "Other": "\U0001F5C2\uFE0F"}
TYPE_COLORS = {"Final Exam": "#E24B4A", "Test / Quiz": "#F2A516", "Assignment": "#3B82F6",
               "Lecture Notes": "#10B4AC", "Report": "#7F77DD", "Other": "#6B7280", "-": "#6B7280"}

@st.cache_resource
def load_model():
    v = joblib.load(os.path.join(HERE, "vectorizer.joblib"))
    m = joblib.load(os.path.join(HERE, "model.joblib"))
    return v, m

vectorizer, model = load_model()

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def detect_doc_type(text):
    t = " " + text.lower() + " "
    def has(*keys):
        return any(k in t for k in keys)
    if has("final examination", "final exam", "semester examination",
           "instructions to candidates", "answer all questions", "question booklet", "answer booklet"):
        return "Final Exam"
    if has("quiz"):
        return "Test / Quiz"
    if has(" test ", "class test", "mid-term", "midterm", "mid term"):
        return "Test / Quiz"
    if has("assignment", "coursework", "mini project", "mini-project", "group project"):
        return "Assignment"
    if has("lecture", "chapter", "slide", "learning outcome", "objectives", "syllabus"):
        return "Lecture Notes"
    if has("this report", "report presents", "abstract", "technical report", "analysis report"):
        return "Report"
    return "Other"

MONTHS_FULL = ["January", "February", "March", "April", "May", "June",
               "July", "August", "September", "October", "November", "December"]
_YEAR = r"(?:201[5-9]|202[0-8])"

def detect_date(text, filename=""):
    """Best guess at the document's own year and month from its text / filename.
    The user can still correct it with the pickers before saving."""
    now = datetime.now()
    hay = (filename or "") + "  " + (text or "")
    low = hay.lower()
    mnames = "|".join(m.lower() for m in MONTHS_FULL)

    def pick(cands):
        return int(max(set(cands), key=lambda y: (cands.count(y), -cands.index(y))))

    adj = re.findall(r"(?:%s)\s+(%s)" % (mnames, _YEAR), low)          # "january 2026", "20 april 2026"
    allyrs = re.findall(r"(?<!\d)(%s)(?!\d)" % _YEAR, low)             # any standalone year in range
    if adj:
        year, found = pick(adj), True
    elif allyrs:
        year, found = pick(allyrs), True
    else:
        year, found = now.year, False                                 # nothing in the document -> let user decide

    month = now.month
    if found:
        m = re.search(r"(%s)\s+%d" % (mnames, year), low)             # month sitting before the chosen year
        if m:
            month = MONTHS_FULL.index(m.group(1).capitalize()) + 1
        else:
            best = None
            for i, mn in enumerate(MONTHS_FULL, start=1):
                p = low.find(mn.lower())
                if p != -1 and (best is None or p < best):
                    best, month = p, i
    return year, month, found

def softmax(xs):
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps)
    return [e / s for e in exps]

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
        existing = [row[1] for row in con.execute("PRAGMA table_info(documents)").fetchall()]
        for col in ("fingerprint", "doc_type", "all_courses"):
            if col not in existing:
                con.execute(f"ALTER TABLE documents ADD COLUMN {col} TEXT")

init_db()

def fingerprint_of(text):
    return hashlib.sha256(clean_text(text).encode("utf-8")).hexdigest()

def find_duplicate(fp):
    with db() as con:
        cur = con.execute(
            "SELECT filename, created FROM documents WHERE fingerprint=? ORDER BY id DESC LIMIT 1", (fp,))
        return cur.fetchone()

def add_doc(filename, programme, snippet, fingerprint, doc_type, all_courses, created=None):
    if not created:
        created = datetime.now().strftime("%Y-%m-%d %H:%M")
    with db() as con:
        con.execute(
            "INSERT INTO documents(filename, programme, snippet, created, fingerprint, doc_type, all_courses) "
            "VALUES (?,?,?,?,?,?,?)",
            (filename, programme, snippet, created, fingerprint, doc_type, all_courses),
        )

def courses_of(all_courses, programme):
    """Every course a document belongs to (all the courses it fits, not just the best one)."""
    if all_courses and all_courses.strip():
        return [c.strip() for c in all_courses.split(",") if c.strip()]
    return [programme] if programme else []

def get_docs(programme="All", doc_type="All", year="All", month="All"):
    with db() as con:
        rows = con.execute(
            "SELECT filename, COALESCE(NULLIF(all_courses,''), programme), "
            "COALESCE(doc_type,'-'), created, programme, all_courses "
            "FROM documents ORDER BY id DESC").fetchall()
    out = []
    for filename, course_disp, dtype, created, prog_val, all_courses in rows:
        courses = courses_of(all_courses, prog_val)
        yr = (created or "")[:4]
        yr = yr if yr.isdigit() else ""        # "" means the document has no stored date
        if programme and programme != "All" and programme not in courses:
            continue
        if doc_type and doc_type != "All" and dtype != doc_type:
            continue
        if year and year != "All":
            if year == "Undated":
                if yr:
                    continue
            elif yr != str(year):
                continue
        if month and month != "All" and (created or "")[5:7] != month:
            continue
        out.append((filename, course_disp, dtype, created if created else "Unknown"))
    return out

def archive_years():
    with db() as con:
        ys = {(" " + (r[0] or ""))[1:5] for r in con.execute("SELECT created FROM documents").fetchall()}
    return sorted([y for y in ys if y.strip()], reverse=True)

def counts():
    # a multi-course document is counted under every course it belongs to
    tally = {}
    with db() as con:
        for prog_val, all_courses in con.execute("SELECT programme, all_courses FROM documents").fetchall():
            for c in courses_of(all_courses, prog_val):
                tally[c] = tally.get(c, 0) + 1
    return tally

def type_counts():
    with db() as con:
        return dict(con.execute(
            "SELECT COALESCE(doc_type,'-'), COUNT(*) FROM documents GROUP BY doc_type").fetchall())

def all_created():
    with db() as con:
        return [r[0] for r in con.execute("SELECT created FROM documents").fetchall()]

def clear_docs():
    with db() as con:
        con.execute("DELETE FROM documents")

st.set_page_config(page_title="Academic Document Classifier", page_icon="\U0001F4C4", layout="centered")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stTextArea, .stFileUploader, .stButton, .stSelectbox { font-family: 'Poppins', sans-serif; }
#MainMenu, footer {visibility: hidden;}
.block-container, [data-testid="stMainBlockContainer"] {max-width: 1000px !important; padding-top: 7vh !important;}
.stMarkdown p, .stFileUploader label, .stSelectbox label {font-size: 17px !important;}
.stTabs [data-baseweb="tab"] {font-size: 18px !important;}
.hero {background: linear-gradient(135deg,#1B3663 0%,#12274A 55%,#0E1B2E 100%);
  border:1px solid rgba(242,165,22,.30); border-radius:20px; padding:30px 36px; margin-bottom:22px;
  box-shadow:0 10px 30px rgba(0,0,0,.35); display:flex; align-items:center; gap:24px;}
.hero-emblem {width:76px;height:76px;border-radius:18px;background:rgba(255,255,255,.08);
  display:flex;align-items:center;justify-content:center;font-size:40px;flex:0 0 auto;}
.hero-emblem img{width:76px;height:76px;object-fit:contain;border-radius:18px;background:#fff;padding:6px;}
.hero .kicker{color:#F2A516;font-weight:600;font-size:14px;letter-spacing:2px;margin:0 0 5px;}
.hero h1{color:#fff;font-size:34px;font-weight:700;margin:0;line-height:1.15;}
.hero .sub{color:#A9B8D4;font-weight:400;font-size:16px;margin:8px 0 0;}
.result-badge{border-radius:16px;padding:24px 28px;color:#fff;text-align:center;
  box-shadow:0 8px 24px rgba(0,0,0,.30);margin:14px 0 6px;}
.result-badge .rb-small{font-size:14px;opacity:.9;letter-spacing:1px;text-transform:uppercase;}
.result-badge .rb-big{font-size:32px;font-weight:700;margin:6px 0 4px;}
.result-badge .rb-conf{font-size:18px;opacity:.95;}
.type-pill{display:flex;align-items:center;justify-content:center;gap:10px;margin:8px 0 2px;
  background:#16294A;border:1px solid rgba(255,255,255,.12);border-radius:12px;padding:12px 18px;
  color:#EAF0F8;font-size:17px;font-weight:500;}
.type-pill b{color:#F2A516;font-weight:600;}
.conf-wrap{margin:20px 0 8px;}
.conf-title{font-size:15px;color:#A9B8D4;letter-spacing:1px;text-transform:uppercase;margin-bottom:12px;}
.conf-row{display:flex;align-items:center;gap:16px;margin:12px 0;}
.conf-label{flex:0 0 230px;font-size:15px;color:#EAF0F8;display:flex;align-items:center;gap:10px;}
.conf-dot{width:13px;height:13px;border-radius:50%;flex:0 0 auto;}
.conf-track{flex:1;height:16px;border-radius:9px;background:rgba(255,255,255,.09);overflow:hidden;}
.conf-fill{height:100%;border-radius:9px;transition:width .5s ease;}
.conf-pct{flex:0 0 56px;text-align:right;font-size:16px;font-weight:600;color:#EAF0F8;}
.metric-card{background:#16294A;border-radius:16px;padding:22px 14px;text-align:center;
  border-top:5px solid #888;box-shadow:0 6px 18px rgba(0,0,0,.25);}
.metric-card .mc-label{font-size:15px;color:#A9B8D4;font-weight:600;letter-spacing:1px;}
.metric-card .mc-num{font-size:44px;font-weight:700;color:#fff;line-height:1.1;margin-top:4px;}
.dash-head{background:linear-gradient(135deg,#1B3663 0%,#12274A 60%,#0E1B2E 100%);
  border:1px solid rgba(242,165,22,.30);border-radius:18px;padding:22px 28px;margin:6px 0 20px;
  box-shadow:0 8px 24px rgba(0,0,0,.3);}
.dash-head h2{color:#fff;font-size:26px;font-weight:700;margin:0;}
.dash-head p{color:#A9B8D4;font-size:14px;margin:6px 0 0;}
.stat-card{background:#16294A;border-radius:16px;padding:20px 18px;box-shadow:0 6px 18px rgba(0,0,0,.25);
  border-left:5px solid #F2A516;}
.stat-card .s-num{font-size:40px;font-weight:700;color:#fff;line-height:1;}
.stat-card .s-lab{font-size:14px;color:#A9B8D4;font-weight:500;margin-top:6px;}
.lock-card{background:#16294A;border:1px solid rgba(242,165,22,.25);border-radius:16px;
  padding:26px 28px;margin:10px 0;text-align:center;box-shadow:0 6px 18px rgba(0,0,0,.25);}
.lock-card .lk-icon{font-size:40px;}
.lock-card .lk-title{font-size:20px;font-weight:600;color:#EAF0F8;margin:8px 0 4px;}
.lock-card .lk-sub{font-size:14px;color:#A9B8D4;}
.stButton>button{border-radius:12px;font-weight:600;font-size:17px;padding:.7rem 1.5rem;border:0;}
div[data-testid="stFileUploaderDropzone"]{border-radius:12px;padding:1.4rem;}
</style>
"""

logo_path = os.path.join(HERE, "logo.png")
if os.path.exists(logo_path):
    with open(logo_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    emblem = f'<div class="hero-emblem"><img src="data:image/png;base64,{b64}"></div>'
else:
    emblem = '<div class="hero-emblem">\U0001F4C4</div>'

hero = (
    '<div class="hero">' + emblem +
    '<div>'
    '<p class="kicker">UNIVERSITI TEKNOLOGI PETRONAS</p>'
    '<h1>Academic Document Classifier</h1>'
    '<p class="sub">Automatically sorts academic documents into CS, IT or IS by their content.</p>'
    '</div></div>'
)
st.markdown(CSS + hero, unsafe_allow_html=True)

def bar_block(title, data_dict, color_map):
    if not data_dict:
        return f'<div class="conf-wrap"><div class="conf-title">{title}</div>' \
               '<p style="color:#A9B8D4">No data yet.</p></div>'
    maxv = max(data_dict.values()) or 1
    html = f'<div class="conf-wrap"><div class="conf-title">{title}</div>'
    for label, val in sorted(data_dict.items(), key=lambda kv: kv[1], reverse=True):
        color = color_map.get(label, "#3B82F6")
        w = round(val / maxv * 100)
        html += (
            '<div class="conf-row">'
            f'<div class="conf-label"><span class="conf-dot" style="background:{color}"></span>{label}</div>'
            f'<div class="conf-track"><div class="conf-fill" style="width:{w}%;background:{color}"></div></div>'
            f'<div class="conf-pct">{val}</div>'
            '</div>'
        )
    return html + '</div>'

tab1, tab2, tab3 = st.tabs(["\U0001F50E  Classify", "\U0001F5C2\uFE0F  Archive", "\U0001F4CA  Admin Dashboard"])

with tab1:
    st.write("Upload an academic document to automatically identify its programme and document type. "
             "The system reads PDF, Word, image, and text files, applying OCR to scanned pages where needed.")
    uploaded = st.file_uploader("Upload a document", type=["pdf", "docx", "txt", "png", "jpg", "jpeg"])

    if st.button("Classify", type="primary"):
        if uploaded is None:
            st.warning("Please upload a document first.")
            st.session_state.pop("last", None)
        else:
            text = extract_text(uploaded)
            if not text.strip():
                st.warning("No readable text found in that file. Try a different document.")
                st.session_state.pop("last", None)
            else:
                X = vectorizer.transform([clean_text(text)])
                scores = [float(s) for s in model.decision_function(X)[0]]
                classes = list(model.classes_)
                probs = softmax(scores)
                pmap = dict(zip(classes, probs))
                top = max(range(len(classes)), key=lambda i: probs[i])
                pred = classes[top] if probs[top] >= OTHER_THRESHOLD else "Other"
                if pred == "Other":
                    courses = ["Other"]
                else:
                    courses = sorted([c for c in classes if pmap[c] >= MULTI_THRESHOLD],
                                     key=lambda c: pmap[c], reverse=True)
                    if pred not in courses:
                        courses = [pred] + courses
                dyear, dmonth, dfound = detect_date(text, uploaded.name)
                st.session_state["last"] = {
                    "filename": uploaded.name, "programme": pred, "courses": courses,
                    "doc_type": detect_doc_type(text), "snippet": " ".join(text.split())[:300],
                    "scores": scores, "classes": classes, "topprob": probs[top],
                    "fingerprint": fingerprint_of(text),
                    "det_year": dyear, "det_month": dmonth, "det_found": dfound,
                }

    if "last" in st.session_state:
        r = st.session_state["last"]
        pred = r["programme"]; dtype = r["doc_type"]; classes = r["classes"]
        probs = softmax(r["scores"])
        pct = {classes[i]: round(probs[i] * 100) for i in range(len(classes))}
        toppct = round(r["topprob"] * 100)
        conf_line = (f"Confidence {toppct}%" if pred != "Other"
                     else f"No programme reached the {int(OTHER_THRESHOLD*100)}% threshold (top was {toppct}%)")
        st.markdown(
            f'<div class="result-badge" style="background:{COLORS[pred]}">'
            f'<div class="rb-small">Predicted programme</div>'
            f'<div class="rb-big">{EMOJI[pred]}  {pred} \u2014 {FULL[pred]}</div>'
            f'<div class="rb-conf">{conf_line}</div></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="type-pill">{TYPE_EMOJI[dtype]} Document type: <b>{dtype}</b></div>',
                    unsafe_allow_html=True)

        courses = r.get("courses", [pred])
        if pred != "Other" and len(courses) >= 2:
            course_str = ", ".join(f"{c} ({pct[c]}%)" for c in courses)
            st.markdown(f'<div class="type-pill">\U0001F517 Fits multiple courses: <b>{course_str}</b></div>',
                        unsafe_allow_html=True)
            st.info("This document's content spans more than one programme, so it has been flagged "
                    "for every course it fits. The first one is the best match.")

        if pred == "Other":
            st.info("This document did not clearly match Computer Science, Information Technology "
                    "or Information Systems, so it has been classified as **Other**.")

        order = sorted(range(len(classes)), key=lambda i: probs[i], reverse=True)
        rows_html = '<div class="conf-title">Confidence by programme</div>'
        for i in order:
            cls = classes[i]
            rows_html += (
                '<div class="conf-row">'
                f'<div class="conf-label"><span class="conf-dot" style="background:{COLORS[cls]}"></span>{cls} \u2014 {FULL[cls]}</div>'
                f'<div class="conf-track"><div class="conf-fill" style="width:{pct[cls]}%;background:{COLORS[cls]}"></div></div>'
                f'<div class="conf-pct">{pct[cls]}%</div></div>')
        st.markdown(f'<div class="conf-wrap">{rows_html}</div>', unsafe_allow_html=True)

        dup = find_duplicate(r["fingerprint"])
        if dup:
            st.warning(f"\u26A0\uFE0F Possible duplicate: a document with identical content is already in "
                       f"the archive \u2014 saved as '{dup[0]}' on {dup[1]}.")
        allow_dup = st.checkbox("Save even if it is a duplicate") if dup else False

        UNKNOWN = "Unknown"
        now_dt = datetime.now()
        yr_opts = list(range(now_dt.year, 2014, -1))
        dyear = r.get("det_year") or now_dt.year
        if dyear not in yr_opts:
            yr_opts = sorted(set(yr_opts) | {dyear}, reverse=True)
        yr_opts = yr_opts + [UNKNOWN]
        dmonth = r.get("det_month") or now_dt.month
        found = r.get("det_found", False)
        if found:
            default_year = dyear
            note = ("<span style='color:#34D399'>\u2713 Year read from the document.</span> "
                    "Change it below if it is wrong.")
        else:
            default_year = UNKNOWN
            note = ("<span style='color:#F2A516'>\u26a0\ufe0f No date found in this document.</span> "
                    "Set the year if you know it, or leave it as <b>Unknown</b>.")
        st.markdown('<div class="conf-title" style="margin-top:12px">\U0001F4C5 Document date</div>'
                    f'<p style="color:#A9B8D4;font-size:14px;margin:-2px 0 8px">{note}</p>',
                    unsafe_allow_html=True)
        dcol1, dcol2 = st.columns(2)
        with dcol1:
            sel_year = st.selectbox("Year", yr_opts, index=yr_opts.index(default_year),
                                    key=f"yr_{r['fingerprint']}")
        with dcol2:
            sel_month_name = st.selectbox("Month", MONTHS_FULL, index=dmonth - 1,
                                          key=f"mo_{r['fingerprint']}",
                                          disabled=(sel_year == UNKNOWN))
        sel_month = MONTHS_FULL.index(sel_month_name) + 1

        if st.button("\U0001F4BE  Save to archive"):
            if dup and not allow_dup:
                st.error("Not saved \u2014 this document is already in the archive. "
                         "Tick the box above if you still want to add it.")
            else:
                if sel_year == UNKNOWN:
                    created, when = "", "unknown date"
                else:
                    day = now_dt.day if (sel_year == now_dt.year and sel_month == now_dt.month) else 1
                    created = f"{int(sel_year):04d}-{sel_month:02d}-{day:02d} {now_dt:%H:%M}"
                    when = f"dated {sel_month_name} {sel_year}"
                add_doc(r["filename"], r["programme"], r["snippet"], r["fingerprint"],
                        r["doc_type"], ", ".join(courses), created)
                st.success(f"Saved '{r['filename']}' under {', '.join(courses)}  ({dtype}) \u2014 {when}.")
                st.toast("Added to archive", icon="\u2705")

with tab2:
    st.subheader("Document Archive")
    c = counts()
    cols = st.columns(4)
    for col, cls in zip(cols, ["CS", "IT", "IS", "Other"]):
        col.markdown(
            f'<div class="metric-card" style="border-top-color:{COLORS[cls]}">'
            f'<div class="mc-label">{EMOJI[cls]} {cls}</div>'
            f'<div class="mc-num">{c.get(cls, 0)}</div></div>', unsafe_allow_html=True)
    st.write("")
    MONTHS = {"All": "All", "January": "01", "February": "02", "March": "03", "April": "04",
              "May": "05", "June": "06", "July": "07", "August": "08", "September": "09",
              "October": "10", "November": "11", "December": "12"}
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        prog_choice = st.selectbox("Filter by programme", ["All", "CS", "IT", "IS", "Other"])
    with f2:
        type_choice = st.selectbox("Filter by document type", ["All"] + DOC_TYPES)
    with f3:
        year_choice = st.selectbox("Filter by year", ["All"] + archive_years() + ["Undated"])
    with f4:
        month_name = st.selectbox("Filter by month", list(MONTHS.keys()))
    rows = get_docs(prog_choice, type_choice, year_choice, MONTHS[month_name])
    if rows:
        st.dataframe(pd.DataFrame(rows, columns=["File", "Course(s)", "Type", "Date"]),
                     use_container_width=True, hide_index=True)
        if st.button("Clear archive"):
            clear_docs(); st.rerun()
    else:
        st.info("No documents match this filter yet. Classify a document, then click 'Save to archive'.")

with tab3:
    if ADMIN_PASSWORD and not st.session_state.get("admin_ok"):
        st.markdown(
            '<div class="lock-card"><div class="lk-icon">\U0001F512</div>'
            '<div class="lk-title">Administrator access</div>'
            '<div class="lk-sub">This dashboard is for administrators. Enter the password to continue.</div></div>',
            unsafe_allow_html=True)
        pw = st.text_input("Administrator password", type="password", key="adminpw")
        if st.button("Enter dashboard"):
            if pw == ADMIN_PASSWORD:
                st.session_state["admin_ok"] = True
                st.rerun()
            else:
                st.error("Incorrect password.")
    else:
        st.markdown(
            '<div class="dash-head"><h2>\U0001F4CA Administrator Dashboard</h2>'
            '<p>Archive management overview \u00b7 Universiti Teknologi PETRONAS</p></div>',
            unsafe_allow_html=True)

        created = all_created()
        if not created:
            st.info("The archive is empty. Classify and save some documents first, then come back here.")
        else:
            now = datetime.now()
            total = len(created)
            this_year = sum(1 for cr in created if cr and cr[:4] == f"{now.year:04d}")
            this_month = sum(1 for cr in created if cr and cr[:7] == f"{now.year:04d}-{now.month:02d}")
            tc = type_counts()
            n_types = len([k for k in tc if k and k != "-"])

            s1, s2, s3, s4 = st.columns(4)
            for col, num, lab in [(s1, total, "Total documents"), (s2, this_year, f"This year ({now.year})"),
                                  (s3, this_month, "This month"), (s4, n_types, "Document types")]:
                col.markdown(f'<div class="stat-card"><div class="s-num">{num}</div>'
                             f'<div class="s-lab">{lab}</div></div>', unsafe_allow_html=True)
            st.write("")

            b1, b2 = st.columns(2)
            with b1:
                st.markdown(bar_block("Documents by programme", counts(), COLORS), unsafe_allow_html=True)
            with b2:
                st.markdown(bar_block("Documents by type", tc, TYPE_COLORS), unsafe_allow_html=True)

            by_month = {}
            for cr in created:
                if cr and len(cr) >= 7:
                    by_month[cr[:7]] = by_month.get(cr[:7], 0) + 1
            if by_month:
                st.markdown('<div class="conf-title" style="margin-top:14px">Documents by month and year</div>',
                            unsafe_allow_html=True)
                mdf = pd.DataFrame(sorted(by_month.items()), columns=["Month", "Documents"])
                st.bar_chart(mdf, x="Month", y="Documents", color="#10B4AC")
            undated = sum(1 for cr in created if not (cr and len(cr) >= 4 and cr[:4].isdigit()))
            if undated:
                st.caption(f"ℹ️ {undated} document(s) have an unknown date and are not shown on the timeline.")

            st.markdown('<div class="conf-title" style="margin-top:6px">Recent uploads</div>',
                        unsafe_allow_html=True)
            recent = get_docs()[:8]
            st.dataframe(pd.DataFrame(recent, columns=["File", "Course(s)", "Type", "Date"]),
                         use_container_width=True, hide_index=True)

            if st.button("Log out of dashboard"):
                st.session_state.pop("admin_ok", None)
                st.rerun()
