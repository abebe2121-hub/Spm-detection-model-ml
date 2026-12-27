
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Step 1: Load cleaned dataset
df = pd.read_csv("data/cleaned_sms.csv")

X = df["message"]
y = df["label"]

# Step 2: Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("========== DATA SPLIT ==========")
print("Training messages:", len(X_train))
print("Testing messages:", len(X_test))

# Step 3: Define two classical ML models
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    )
}

results = []

# Step 4: Train and evaluate each model
for name, algorithm in models.items():

    print(f"\n========== {name} ==========")

    # Pipeline prevents TF-IDF data leakage
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            max_features=3000
        )),
        ("classifier", algorithm)
    ])

    # Train model
    pipeline.fit(X_train, y_train)

    # Predict test messages
    y_pred = pipeline.predict(X_test)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, pos_label="spam", zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, pos_label="spam", zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, pos_label="spam", zero_division=0
    )

    print("Accuracy:", round(accuracy, 4))
    print("Spam Precision:", round(precision, 4))
    print("Spam Recall:", round(recall, 4))
    print("Spam F1-score:", round(f1, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test, y_pred, zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(
        y_test, y_pred, labels=["ham", "spam"]
    ))

    # Save model pipeline
    filename = name.lower().replace(" ", "_")
    joblib.dump(
        pipeline,
        f"model/{filename}_pipeline.joblib"
    )

    # Store actual evaluation results
    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1
    })

# Step 5: Compare model performance
comparison = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")
print(comparison.to_string(index=False))

comparison.to_csv(
    "model/classical_model_comparison.csv",
    index=False
)

print("\nClassical ML training completed successfully!")
print("Models and comparison results saved.")
