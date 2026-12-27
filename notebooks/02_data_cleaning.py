
import pandas as pd

# Step 1: Load the original dataset
dataset_path = "data/SMSSpamCollection"

df = pd.read_csv(
    dataset_path,
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="utf-8"
)

print("Original dataset shape:", df.shape)

# Step 2: Check missing values
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# Step 3: Remove duplicate records
df = df.drop_duplicates()

# Step 4: Remove rows with missing values, if any
df = df.dropna(subset=["label", "message"])

# Step 5: Remove unnecessary spaces
df["label"] = df["label"].str.strip().str.lower()
df["message"] = df["message"].str.strip()

# Step 6: Keep only valid labels
df = df[df["label"].isin(["ham", "spam"])]

# Step 7: Remove empty messages
df = df[df["message"] != ""]

# Step 8: Remove duplicates again after normalization
df = df.drop_duplicates(subset=["label", "message"])

# Step 9: Reset row numbering
df = df.reset_index(drop=True)

# Step 8: Reset row numbering
df = df.reset_index(drop=True)

# Step 9: Save cleaned dataset
output_path = "data/cleaned_sms.csv"
df.to_csv(output_path, index=False)

# Step 10: Display cleaning results
print("\n========== CLEANING RESULTS ==========")
print("Cleaned dataset shape:", df.shape)
print("Remaining duplicates:", df.duplicated().sum())
print("\nClass distribution:")
print(df["label"].value_counts())

print("\nCleaned dataset saved successfully:", output_path)
