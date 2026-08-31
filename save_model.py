import os
import re
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "dataset.csv"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean"] = df["text"].apply(clean_text)

vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(df["clean"])
y = df["label"]

model = LinearSVC(max_iter=5000)
model.fit(X, y)

joblib.dump(vectorizer, os.path.join(HERE, "vectorizer.joblib"))
joblib.dump(model, os.path.join(HERE, "model.joblib"))
print("Trained on", X.shape[0], "documents")
print("Saved: model.joblib and vectorizer.joblib")

v = joblib.load(os.path.join(HERE, "vectorizer.joblib"))
m = joblib.load(os.path.join(HERE, "model.joblib"))
sample = "Explain how subnetting and IP addressing work in a network."
pred = m.predict(v.transform([clean_text(sample)]))[0]
print(f"Sanity check -> '{sample}'  =>  {pred}")