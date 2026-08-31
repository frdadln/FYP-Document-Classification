import os
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

HERE = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(HERE, "dataset.csv")

df = pd.read_csv(csv_path)
print("STEP 1 — Loaded dataset")
print(f"  Total documents: {len(df)}")
for label, count in df["label"].value_counts().items():
    print(f"    {label}: {count}")

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean"] = df["text"].apply(clean_text)
print("\nSTEP 2 — Cleaned the text (example):")
print(f"  BEFORE: {df['text'].iloc[0]}")
print(f"  AFTER : {df['clean'].iloc[0]}")

vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(df["clean"])
y = df["label"]
vocab = vectorizer.get_feature_names_out()
print("\nSTEP 3 — Converted text to TF-IDF numbers")
print(f"  Matrix shape: {X.shape}  (rows = documents, columns = unique words)")
print(f"  Vocabulary size: {len(vocab)} unique words")

print("\nDone. Preprocessing works — ready for Step 3.")