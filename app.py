from flask import Flask, render_template, request
from src.utils import load_artifacts, preprocess_text, text_signals
from src.expert_system import FakeNewsExpert

app = Flask(__name__)

model, vectorizer = load_artifacts()
expert = FakeNewsExpert()

@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    if request.method == "POST":
        text = request.form["article_text"]

        # ML prediction
        cleaned = preprocess_text(text)
        X = vectorizer.transform([cleaned])
        proba = model.predict_proba(X)[0][1]

        # signals for rule-based explanation
        signals = text_signals(text, vectorizer)
        explanation = expert.explain(proba, signals)

        result = {
            "probability": float(proba),
            "label": explanation["label"],
            "reasons": explanation["reasons"],
            "recommendation": explanation["recommendation"]
        }

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
