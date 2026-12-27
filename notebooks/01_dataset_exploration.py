
# SMS Spam Detection - Dataset Exploration
# Step 1: Import Pandas

import pandas as pd

# Step 2: Define the dataset location
dataset_path = "data/SMSSpamCollection"

# Step 3: Load the dataset
df = pd.read_csv(
    dataset_path,
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="utf-8"
)

# Step 4: Display dataset information
print("\n========== DATASET OVERVIEW ==========")

print("\nDataset shape (rows, columns):")
print(df.shape)

print("\nFirst 5 messages:")
print(df.head())

print("\nColumn information:")
df.info()

# Step 5: Check missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# Step 6: Check duplicate messages
print("\n========== DUPLICATE RECORDS ==========")
print("Duplicate rows:", df.duplicated().sum())

# Step 7: Count Ham and Spam messages
print("\n========== CLASS DISTRIBUTION ==========")
print(df["label"].value_counts())

# Step 8: Calculate message lengths
df["message_length"] = df["message"].astype(str).apply(len)

print("\n========== MESSAGE LENGTH ==========")
print(df["message_length"].describe())


# Step 9: Calculate class percentages

print("\n========== CLASS PERCENTAGES ==========")

class_percentages = df["label"].value_counts(normalize=True) * 100

print(class_percentages.round(2))

# Step 10: Visualize class distribution

import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="label",
    hue="label",
    order=["ham", "spam"],
    palette={"ham": "seagreen", "spam": "tomato"},
    legend=False
)

plt.title("Distribution of Ham and Spam Messages")
plt.xlabel("Message Category")
plt.ylabel("Number of Messages")
plt.tight_layout()

plt.savefig("screenshots/class_distribution.png")
plt.show()

# Step 11: Visualize message lengths

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="message_length",
    hue="label",
    bins=40,
    element="step",
    stat="count"
)

plt.title("SMS Message Length Distribution")
plt.xlabel("Message Length (Characters)")
plt.ylabel("Number of Messages")
plt.tight_layout()

plt.savefig("screenshots/message_length_distribution.png")
plt.show()

print("\nCharts saved successfully in the screenshots folder.")
