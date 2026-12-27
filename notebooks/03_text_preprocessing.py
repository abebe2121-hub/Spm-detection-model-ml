
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# Step 1: Load the cleaned dataset
df = pd.read_csv("data/cleaned_sms.csv")

print("Dataset shape:", df.shape)

# Step 2: Separate messages and labels
X = df["message"]
y = df["label"]

# Step 3: Create TF-IDF vectorizer
tfidf = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    max_features=3000
)

# Step 4: Convert SMS messages into numerical features
X_tfidf = tfidf.fit_transform(X)

# Step 5: Display results
print("\n========== TF-IDF RESULTS ==========")

print("Original messages:", len(X))
print("TF-IDF matrix shape:", X_tfidf.shape)

print("\nFirst 20 vocabulary words:")
print(tfidf.get_feature_names_out()[:20])

print("\nFirst message:")
print(X.iloc[0])

print("\nNumerical representation of first message:")
print(X_tfidf[0].toarray())

print("\nTF-IDF preprocessing completed successfully!")
