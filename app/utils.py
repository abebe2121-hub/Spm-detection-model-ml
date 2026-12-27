
import joblib
from pathlib import Path
import re

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "ann_pipeline.joblib"

model = joblib.load(MODEL_PATH)


def predict_message(message):
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Please enter a valid SMS message.")

    prediction = str(model.predict([message])[0])

    probabilities = model.predict_proba([message])[0]

    class_probabilities = {
        str(label): float(probability)
        for label, probability in zip(model.classes_, probabilities)
    }

    confidence = class_probabilities[prediction]

    # Identify words that influence the spam probability
    words = re.findall(r"\b[\w']+\b", message.lower())
    unique_words = list(dict.fromkeys(words))

    original_spam_probability = class_probabilities.get("spam", 0.0)
    word_importance = []

    for word in unique_words:
        modified_message = re.sub(
            rf"\b{re.escape(word)}\b",
            "",
            message,
            flags=re.IGNORECASE
        )

        modified_probabilities = model.predict_proba(
            [modified_message]
        )[0]

        modified_classes = [
            str(label) for label in model.classes_
        ]

        spam_index = modified_classes.index("spam")
        modified_spam_probability = float(
            modified_probabilities[spam_index]
        )

        impact = original_spam_probability - modified_spam_probability

        word_importance.append({
            "word": word,
            "impact": impact
        })

    word_importance.sort(
        key=lambda item: abs(item["impact"]),
        reverse=True
    )

    return {
        "prediction": prediction,
        "confidence": confidence,
        "probabilities": class_probabilities,
        "important_words": word_importance[:5]
    }
