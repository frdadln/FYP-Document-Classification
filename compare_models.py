"""
compare_models.py - compare the four classifiers using 5-fold cross-validation.
Reads dataset.csv, cleans the text, and reports the mean accuracy (and standard
deviation) of each model so the best one can be selected.
"""
import os, re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score

HERE = os.path.dirname(os.path.abspath(__file__))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df = pd.read_csv(os.path.join(HERE, "dataset.csv"))
X = df["text"].apply(clean_text)
y = df["label"]

models = {
    "Naive Bayes": MultinomialNB(),
    "SVM (LinearSVC)": LinearSVC(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
print("5-FOLD CROSS-VALIDATION  -  ACCURACY")
print("=" * 60)
results = []
for name, model in models.items():
    pipe = Pipeline([("tfidf", TfidfVectorizer()), ("clf", model)])
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
    results.append((name, scores.mean(), scores.std(), scores))
    folds = "  ".join(f"{s*100:4.1f}" for s in scores)
    print(f"{name:22} mean {scores.mean()*100:5.2f}%   std {scores.std()*100:4.2f}%   folds: [{folds}]")

results.sort(key=lambda r: r[1], reverse=True)
print("=" * 60)
print(f"Best model: {results[0][0]}  ->  {results[0][1]*100:.2f}% mean accuracy")
