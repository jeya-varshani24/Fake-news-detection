import pickle
import sys
from src.utils import preprocess_text

MODEL_PATH = "model/model.pkl"
VECT_PATH = "model/vectorizer.pkl"

def load_artifacts():
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(VECT_PATH, "rb") as f:
        vect = pickle.load(f)
    return model, vect

def predict_text(text):
    model, vect = load_artifacts()

    cleaned = preprocess_text(text)
    X = vect.transform([cleaned])

    if hasattr(model, "predict_proba"):
        proba_fake = model.predict_proba(X)[0][1]
    else:
        proba_fake = float(model.predict(X)[0])

    label = int(model.predict(X)[0])

    return {
        "label": label,                  # 0 = Real, 1 = Fake
        "probability": float(proba_fake) # 0..1
    }

if __name__ == "__main__":
    text = " ".join(sys.argv[1:]) or "Put your article text here"
    print(predict_text(text))
