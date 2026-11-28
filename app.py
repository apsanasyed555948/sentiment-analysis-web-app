import streamlit as st
import pandas as pd
import joblib

@st.cache_resource
def load_model():
    return joblib.load("sentiment_pipeline.joblib")

model = load_model()

st.set_page_config(
    page_title="Sentiment Analysis Web App",
    page_icon="📊",
    layout="wide"
)

st.title("Sentiment Analysis Web App")
st.write("Analyze customer reviews using Machine Learning.")

tab1, tab2 = st.tabs(["Single Review", "Batch CSV Analysis"])

with tab1:
    st.header("Single Review Analysis")
    review = st.text_area("Enter your review:")

    if st.button("Analyze Review"):
        if not review.strip():
            st.warning("Please enter a review.")
        elif len(review.split()) < 3:
            st.warning("Please enter at least 3 words.")
        else:
            prediction = model.predict([review])[0]
            probabilities = model.predict_proba([review])[0]

            st.write("Sentiment:", prediction)
            st.write("Confidence:", f"{max(probabilities):.2%}")

            if prediction == "positive":
                st.success("Positive Review!")
            else:
                st.error("Negative Review!")

with tab2:
    st.header("Batch CSV Analysis")

    uploaded_file = st.file_uploader(
        "Upload your CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)

            if df.empty:
                st.warning("The uploaded CSV is empty.")
            else:
                column = st.selectbox(
                    "Select the review column:",
                    df.columns
                )

                if st.button("Analyze CSV"):
                    reviews = df[column].fillna("").astype(str)
                    valid_reviews = reviews[
                        reviews.str.split().str.len() >= 3
                    ]

                    if valid_reviews.empty:
                        st.warning("No valid reviews found.")
                    else:
                        predictions = model.predict(
                            valid_reviews.tolist()
                        )
                        probabilities = model.predict_proba(
                            valid_reviews.tolist()
                        )

                        results = pd.DataFrame({
                            "Review": valid_reviews.values,
                            "Sentiment": predictions,
                            "Confidence": probabilities.max(axis=1)
                        })

                        st.subheader("Analysis Results")
                        st.dataframe(results)

                        st.subheader("Sentiment Distribution")
                        st.bar_chart(
                            results["Sentiment"].value_counts()
                        )

                        st.write("Total analyzed reviews:", len(results))

                        st.download_button(
                            label="Download Results CSV",
                            data=results.to_csv(index=False),
                            file_name="sentiment_results.csv",
                            mime="text/csv"
                        )
        except pd.errors.EmptyDataError:
            st.error("The uploaded CSV contains no readable data.")
        except Exception as e:
            st.error(f"An error occurred: {e}")
