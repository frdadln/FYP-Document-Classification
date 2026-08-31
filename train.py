import os
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score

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
print(f"Training on {X_train.shape[0]} documents, testing on {X_test.shape[0]} documents\n")

nb = MultinomialNB()
nb.fit(X_train, y_train)
nb_acc = accuracy_score(y_test, nb.predict(X_test))

svm = LinearSVC(max_iter=5000)
svm.fit(X_train, y_train)
svm_acc = accuracy_score(y_test, svm.predict(X_test))

print("Accuracy on the test set:")
print(f"  Naive Bayes : {nb_acc:.1%}")
print(f"  SVM         : {svm_acc:.1%}")
print(f"  Better model: {'SVM' if svm_acc >= nb_acc else 'Naive Bayes'}\n")

examples = [
    "Describe how recursion and the call stack work in a program.",
    "Configure a DNS server and set up subnetting for the network.",
    "Analyse the requirements and design an ERP system for a business.",
]
ex_X = vectorizer.transform([clean_text(e) for e in examples])
print("Predictions on new sentences (using SVM):")
for text, pred in zip(examples, svm.predict(ex_X)):
    print(f"  [{pred}]  {text}")

print("\nDone. Both models trained and making predictions — ready for Step 4.")