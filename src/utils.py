import os
import re
import pickle
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from urllib.parse import urlparse

# Ensure nltk resources (quiet)
def _ensure_nltk():
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)
    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet", quiet=True)
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)

_ensure_nltk()

try:
    STOPWORDS = set(stopwords.words("english"))
except Exception:
    STOPWORDS = set()

LEMMATIZER = WordNetLemmatizer()

MODEL_PATH = os.path.join("model", "model.pkl")
VECT_PATH = os.path.join("model", "vectorizer.pkl")

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    # remove urls/emails
    text = re.sub(r"http\S+|www\S+|[\w\.-]+@[\w\.-]+", " ", text)
    # remove non alpha
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def preprocess_text(text: str) -> str:
    text = clean_text(text)
    if not text:
        return ""
    tokens = text.split()
    if STOPWORDS:
        tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    else:
        tokens = [t for t in tokens if len(t) > 1]
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens]
    return " ".join(tokens)

def load_artifacts():
    if not (os.path.exists(MODEL_PATH) and os.path.exists(VECT_PATH)):
        raise FileNotFoundError("Model/vectorizer not found — train first.")
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(VECT_PATH, "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

# Simple list of sensational words
SENSATIONAL_WORDS = {
    "shocking","breaking","secret","scandal","miracle","unbelievable","exposed","exclusive","click here","must see"
}

def extract_source(text: str) -> str:
    m = re.search(r"(https?://[^\s]+)", text)
    if m:
        netloc = urlparse(m.group(1)).netloc
        return netloc.lower()
    m2 = re.search(r"source[:\-]\s*([A-Za-z0-9\.\-]+)", text, flags=re.I)
    if m2:
        return m2.group(1).lower()
    return "unknown"

def extract_keywords(text: str, vectorizer=None, topk=8):
    # try TF-IDF feature extraction if vectorizer available
    try:
        if vectorizer is not None:
            cleaned = preprocess_text(text)
            vec = vectorizer.transform([cleaned]).toarray()[0]
            if vec.sum() == 0:
                return []
            idxs = vec.argsort()[::-1][:topk]
            feat = vectorizer.get_feature_names_out()
            return [feat[i] for i in idxs if vec[i] > 0]
    except Exception:
        pass
    # fallback: frequent tokens
    tokens = [t for t in re.findall(r"\b[a-zA-Z]{2,}\b", text.lower()) if t not in STOPWORDS]
    freq = {}
    for t in tokens:
        freq[t] = freq.get(t, 0) + 1
    sorted_tokens = sorted(freq.items(), key=lambda x: x[1], reverse=True)
    return [t for t,_ in sorted_tokens[:topk]]

def text_signals(raw_text: str, vectorizer=None):
    full = raw_text or ""
    cleaned = preprocess_text(full)
    word_count = len(full.split())
    exclamations = full.count("!")
    uppercase_chars = sum(1 for c in full if c.isupper())
    uppercase_ratio = (uppercase_chars / (len(full)+1)) if len(full) > 0 else 0.0
    source = extract_source(full)
    keywords = extract_keywords(full, vectorizer=vectorizer, topk=8)
    sensational_count = sum(1 for s in SENSATIONAL_WORDS if s in full.lower())
    has_all_caps_words = any(w.isupper() and len(w) > 2 for w in re.findall(r"\b\w+\b", full))
    return {
        "cleaned": cleaned,
        "length": len(full),
        "word_count": word_count,
        "exclamations": exclamations,
        "uppercase_ratio": uppercase_ratio,
        "source": source,
        "keywords": keywords,
        "sensational_count": sensational_count,
        "has_all_caps_words": has_all_caps_words
    }
