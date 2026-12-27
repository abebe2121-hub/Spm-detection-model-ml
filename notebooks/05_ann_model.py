
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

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

# Step 2: Use the same train/test split as classical models
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("========== ANN DATA SPLIT ==========")
print("Training messages:", len(X_train))
print("Testing messages:", len(X_test))

# Step 3: Build the ANN pipeline
ann_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        max_features=3000
    )),

    # Reduce sparse TF-IDF features to 100 dense features
    ("svd", TruncatedSVD(
        n_components=100,
        random_state=42
    )),

    ("scaler", StandardScaler()),

    ("ann", MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=0.001,
        batch_size=64,
        learning_rate_init=0.001,
        max_iter=50,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=5,
        random_state=42
    ))
])

# Step 4: Train ANN
print("\nTraining ANN model... Please wait.")

ann_pipeline.fit(X_train, y_train)

# Step 5: Make predictions
y_pred = ann_pipeline.predict(X_test)

# Step 6: Evaluate ANN
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred,
    pos_label="spam",
    zero_division=0
)

recall = recall_score(
    y_test, y_pred,
    pos_label="spam",
    zero_division=0
)

f1 = f1_score(
    y_test, y_pred,
    pos_label="spam",
    zero_division=0
)

print("\n========== ANN RESULTS ==========")
print("Accuracy:", round(accuracy, 4))
print("Spam Precision:", round(precision, 4))
print("Spam Recall:", round(recall, 4))
print("Spam F1-score:", round(f1, 4))

print("\nClassification Report:")
print(classification_report(
    y_test, y_pred,
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(
    y_test, y_pred,
    labels=["ham", "spam"]
))

# Step 7: Display training information
ann_model = ann_pipeline.named_steps["ann"]

print("\n========== ANN TRAINING DETAILS ==========")
print("Hidden layers:", ann_model.hidden_layer_sizes)
print("Activation:", ann_model.activation)
print("Maximum iterations:", ann_model.max_iter)
print("Actual iterations:", ann_model.n_iter_)
print("Early stopping:", ann_model.early_stopping)
print("Best validation score:", ann_model.best_validation_score_)

# Step 8: Save trained ANN pipeline
joblib.dump(
    ann_pipeline,
    "model/ann_pipeline.joblib"
)

# Step 9: Save ANN evaluation results
ann_results = pd.DataFrame([{
    "Model": "ANN / MLP",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1-score": f1
}])

ann_results.to_csv(
    "model/ann_model_comparison.csv",
    index=False
)

print("\nANN training completed successfully!")
print("Saved: model/ann_pipeline.joblib")
print("Saved: model/ann_model_comparison.csv")
