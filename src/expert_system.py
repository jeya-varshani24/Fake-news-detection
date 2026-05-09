# src/expert_system.py
# Simple expert-style rules implemented in plain Python.

class FakeNewsExpert:
    def __init__(self):
        pass

    def explain(self, prob, signals):
        """
        prob: float 0..1 (probability of FAKE from ML)
        signals: dict from text_signals()
        Returns: { label, reasons (list), recommendation }
        """

        reasons = []
        recommendation = ""

        # Primary label from probability thresholds
        if prob >= 0.85:
            label = "Strong Fake"
            reasons.append("Model probability is very high for fake content.")
        elif prob >= 0.55:
            label = "Likely Fake"
            reasons.append("Model predicts fake with moderate-to-high confidence.")
        elif prob <= 0.15:
            label = "Strong Real"
            reasons.append("Model probability is very low for fake — looks credible.")
        elif prob <= 0.45:
            label = "Likely Real"
            reasons.append("Model predicts real with moderate confidence.")
        else:
            label = "Mixed / Uncertain"
            reasons.append("Model is uncertain — probability near the decision boundary.")

        # Heuristic rules to augment explanation
        if signals.get("sensational_count", 0) > 0:
            reasons.append("Text contains sensational/clickbait keywords.")
            if not recommendation:
                recommendation = "Avoid sharing until verified from trustworthy sources."

        if signals.get("exclamations", 0) >= 2:
            reasons.append("Multiple exclamation marks found — often used in clickbait/fake posts.")
            if not recommendation:
                recommendation = "Check reliable news outlets."

        if signals.get("has_all_caps_words", False):
            reasons.append("Contains all-caps words (shouting) — may indicate low-quality or sensational content.")
            if not recommendation:
                recommendation = "Prefer professional sources over social posts."

        if signals.get("uppercase_ratio", 0) > 0.2:
            reasons.append("Large percentage of uppercase characters — suspicious formatting.")
            if not recommendation:
                recommendation = "Exercise caution and verify claims."

        if signals.get("source", "unknown") == "unknown":
            reasons.append("No authoritative source URL or publisher detected in the text.")
            if not recommendation:
                recommendation = "Search for the original publisher or cross-check on major outlets."

        # If no recommendation assigned yet, give default based on label
        if not recommendation:
            if label in ("Strong Fake", "Likely Fake"):
                recommendation = "Do not share; verify using fact-checking sites."
            elif label in ("Strong Real", "Likely Real"):
                recommendation = "Likely reliable — still cross-check if critical."
            else:
                recommendation = "Cross-check with multiple reputable sources."

        return {
            "label": label,
            "reasons": reasons,
            "recommendation": recommendation
        }
