import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from imblearn.over_sampling import RandomOverSampler
from src.utils import preprocess_text

DATA_PATH = os.path.join("data", "fake_or_real_news.csv")
MODEL_DIR = "model"
MODEL_FILE = os.path.join(MODEL_DIR, "model.pkl")
VECT_FILE = os.path.join(MODEL_DIR, "vectorizer.pkl")

def load_dataframe(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at {path}")
    df = pd.read_csv(path)
    if "title" in df.columns and "text" in df.columns:
        df["full_text"] = df["title"].astype(str) + " " + df["text"].astype(str)
    elif "text" in df.columns:
        df["full_text"] = df["text"].astype(str)
    else:
        raise ValueError("CSV must contain 'text' or both 'title' and 'text' columns.")
    if "label" not in df.columns:
        raise ValueError("CSV must contain a 'label' column.")
    def map_label(x):
        xs = str(x).strip().lower()
        if xs in {"1","true","fake","f","yes"}:
            return 1
        if xs in {"0","false","real","r","no"}:
            return 0
        try:
            xi = int(xs)
            return 1 if xi == 1 else 0
        except:
            return 1 if "fake" in xs else 0
    df["label"] = df["label"].apply(map_label)
    df = df[["full_text", "label"]].dropna().reset_index(drop=True)
    return df

def main():
    print("Loading dataset...")
    df = load_dataframe(DATA_PATH)
    print("Label counts:\n", df["label"].value_counts())

    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    X = df["full_text"]
    y = df["label"]

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    print(f"Train size: {len(X_train_raw)}, Test size: {len(X_test_raw)}")

    print("Preprocessing text...")
    X_train = X_train_raw.apply(preprocess_text)
    X_test = X_test_raw.apply(preprocess_text)

    print("Balancing with RandomOverSampler...")
    ros = RandomOverSampler(random_state=42)
    X_train_df = X_train.to_frame(name="clean_text")
    X_res, y_res = ros.fit_resample(X_train_df, y_train)
    X_train_res = X_res["clean_text"]

    vectorizer = TfidfVectorizer(max_features=8000, ngram_range=(1,2), min_df=3, stop_words="english", sublinear_tf=True)
    print("Fitting TF-IDF...")
    X_train_vec = vectorizer.fit_transform(X_train_res)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=400, class_weight="balanced", solver="liblinear")
    print("Training model...")
    model.fit(X_train_vec, y_res)

    print("\nModel Evaluation:")
    preds = model.predict(X_test_vec)
    print(classification_report(y_test, preds, digits=4))

    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(MODEL_FILE, "wb") as f:
        pickle.dump(model, f)
    with open(VECT_FILE, "wb") as f:
        pickle.dump(vectorizer, f)

    print(f"\nSaved model to {MODEL_FILE}")
    print(f"Saved vectorizer to {VECT_FILE}")
    print("Training complete.")

if __name__ == "__main__":
    main()
