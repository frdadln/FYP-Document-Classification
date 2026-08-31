import os
import re
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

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

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

labels = ["CS", "IT", "IS"]
models = {
    "Naive Bayes": MultinomialNB(),
    "SVM": LinearSVC(max_iter=5000),
}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("=" * 55)
    print(f"{name} — detailed results")
    print("=" * 55)
    print(classification_report(y_test, y_pred, labels=labels, digits=2, zero_division=0))

    disp = ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, labels=labels, cmap="Blues", colorbar=False
    )
    disp.ax_.set_title(f"Confusion Matrix — {name}")
    fname = f"confusion_{name.lower().replace(' ', '_')}.png"
    plt.savefig(os.path.join(HERE, fname), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved confusion matrix picture: {fname}\n")

print("Done. Metrics printed and confusion matrix pictures saved — Step 4 complete.")