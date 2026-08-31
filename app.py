import os
import re
import joblib
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_model():
    vectorizer = joblib.load(os.path.join(HERE, "vectorizer.joblib"))
    model = joblib.load(os.path.join(HERE, "model.joblib"))
    return vectorizer, model

vectorizer, model = load_model()

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

FULL = {"CS": "Computer Science", "IT": "Information Technology", "IS": "Information Systems"}

st.set_page_config(page_title="Academic Document Classifier", page_icon="📄")
st.title("📄 Academic Document Classifier")
st.write(
    "Paste text from an academic document (for example, an exam question) and the "
    "model will predict whether it belongs to **CS**, **IT**, or **IS**."
)

text = st.text_area("Document text", height=200,
                    placeholder="Paste or type the document text here...")

if st.button("Classify"):
    if not text.strip():
        st.warning("Please enter some text first.")
    else:
        X = vectorizer.transform([clean_text(text)])
        pred = model.predict(X)[0]
        st.success(f"Predicted programme:  {pred} — {FULL[pred]}")

        scores = model.decision_function(X)[0]
        chart_df = pd.DataFrame({"score": scores}, index=list(model.classes_))
        st.caption("Model confidence scores (higher = more likely):")
        st.bar_chart(chart_df)