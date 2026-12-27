
import streamlit as st
import pandas as pd
from pathlib import Path

from utils import predict_message


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_PATH = BASE_DIR / "model" / "final_model_comparison.csv"


# ==========================================
# 2. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SMS Spam Detection Web Guard",
    page_icon="🛡️",
    layout="centered"
)


# ==========================================
# 3. APPLICATION HEADER
# ==========================================

st.title("🛡️ SMS Spam Detection Web Guard")

st.write(
    "Enter an SMS message below to check whether it is "
    "Spam or Ham (normal message)."
)

st.divider()


# ==========================================
# 4. SMS MESSAGE INPUT
# ==========================================

message = st.text_area(
    "Enter your SMS message:",
    placeholder="Example: Congratulations! You won a free prize. Call now!",
    height=150
)


# ==========================================
# 5. PREDICTION BUTTON
# ==========================================

if st.button(
    "🔍 Check SMS",
    type="primary",
    use_container_width=True
):

    if not message.strip():

        st.warning("Please enter an SMS message first.")

    else:

        try:

            # Get prediction from the trained ANN model
            result = predict_message(message)

            prediction = str(result["prediction"])
            confidence = result["confidence"]

            # ----------------------------------
            # PREDICTION RESULT
            # ----------------------------------

            st.divider()

            st.subheader("📌 Prediction Result")

            if prediction == "spam":

                st.error("🚨 SPAM MESSAGE")

            else:

                st.success("✅ HAM - NORMAL MESSAGE")

            # ----------------------------------
            # CONFIDENCE SCORE
            # ----------------------------------

            st.metric(
                "Prediction confidence (estimated)",
                f"{confidence * 100:.2f}%"
            )

            # ----------------------------------
            # CLASS PROBABILITIES
            # ----------------------------------

            st.write("### 📊 Class Probabilities")

            probability_data = pd.DataFrame({
                "Message Type": ["Ham", "Spam"],
                "Probability": [
                    result["probabilities"]["ham"],
                    result["probabilities"]["spam"]
                ]
            })

            st.bar_chart(
                probability_data.set_index("Message Type")
            )

            # ----------------------------------
            # IMPORTANT WORDS
            # ----------------------------------

            st.write("### 🔑 Important Words")

            important_words = result.get("important_words", [])

            if important_words:

                for item in important_words:

                    word = item["word"]
                    impact = item["impact"]

                    if impact > 0:

                        explanation = "Increases spam score"

                    elif impact < 0:

                        explanation = "Decreases spam score"

                    else:

                        explanation = "No measurable change"

                    st.write(
                        f"**{word}** — {explanation} "
                        f"({impact * 100:+.2f} percentage points)"
                    )

            else:

                st.info("No important words identified.")

            st.caption(
                "Word importance is estimated by removing individual "
                "words and measuring changes in the model's spam probability."
            )

        except Exception as error:

            st.error(f"Prediction failed: {error}")


# ==========================================
# 6. MODEL PERFORMANCE COMPARISON
# ==========================================

st.divider()

st.subheader("📊 Model Performance Comparison")

if RESULTS_PATH.exists():

    try:

        comparison = pd.read_csv(RESULTS_PATH)

        # Convert metric values into percentages
        metric_columns = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-score"
        ]

        display_comparison = comparison.copy()

        for column in metric_columns:

            if column in display_comparison.columns:

                display_comparison[column] = (
                    display_comparison[column] * 100
                ).map(lambda value: f"{value:.2f}%")

        # Display readable comparison table
        st.table(display_comparison)

        # Show selected model
        st.success("Selected model: ANN / MLP")

        st.write(
            "ANN / MLP achieved the highest accuracy, recall, "
            "and F1-score among the three tested models."
        )

    except Exception as error:

        st.error(f"Could not display model comparison: {error}")

else:

    st.warning(
        "Model comparison file has not been found. "
        "Please check the model folder."
    )


# ==========================================
# 7. FOOTER
# ==========================================

st.divider()

st.caption(
    "SMS Spam Detection Web Guard | "
    "Powered by Machine Learning (ANN / MLP)"
)

st.caption(
    "Predictions are estimates and may not always be correct."
)
