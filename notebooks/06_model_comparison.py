
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Load results from all three experiments
naive_bayes = pd.read_csv("model/classical_model_comparison.csv")
ann = pd.read_csv("model/ann_model_comparison.csv")

# Step 2: Combine all results
comparison = pd.concat(
    [naive_bayes, ann],
    ignore_index=True
)

# Step 3: Display comparison
print("========== FINAL MODEL COMPARISON ==========")
print(comparison.round(4).to_string(index=False))

# Step 4: Identify the model with the highest F1-score
best_model = comparison.loc[
    comparison["F1-score"].idxmax()
]

print("\n========== BEST MODEL ==========")
print("Selected model:", best_model["Model"])
print("Accuracy:", round(best_model["Accuracy"], 4))
print("Precision:", round(best_model["Precision"], 4))
print("Recall:", round(best_model["Recall"], 4))
print("F1-score:", round(best_model["F1-score"], 4))

# Step 5: Save combined results
comparison.to_csv(
    "model/final_model_comparison.csv",
    index=False
)

# Step 6: Create performance chart
metrics = ["Accuracy", "Precision", "Recall", "F1-score"]

comparison_plot = comparison.set_index("Model")[metrics]

comparison_plot.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Comparison of SMS Spam Detection Models")
plt.xlabel("Machine Learning Models")
plt.ylabel("Performance Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig("screenshots/model_comparison.png")
plt.show()

print("\nFinal comparison saved successfully!")
