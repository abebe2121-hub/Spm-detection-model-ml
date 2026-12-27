
import joblib
from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Saved ANN model path
MODEL_PATH = BASE_DIR / "model" / "ann_pipeline.joblib"

# Load the actual trained model
model = joblib.load(MODEL_PATH)


def predict_message(message):
    """
    Predict whether an SMS message is Ham or Spam.
    """

    # Validate input
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Please enter a valid SMS message.")

    # Make prediction
    prediction = model.predict([message])[0]

    # Get prediction probabilities
    probabilities = model.predict_proba([message])[0]

    # Get class names and corresponding probabilities
    class_probabilities = dict(
        zip(model.classes_, probabilities)
    )

    confidence = float(class_probabilities[prediction])

    return {
        "prediction": prediction,
        "confidence": confidence,
        "probabilities": {
            label: float(probability)
            for label, probability in class_probabilities.items()
        }
    }
