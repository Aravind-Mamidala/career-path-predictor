import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Load saved artifacts
model = joblib.load("best_rf_model.pkl")
ohe = joblib.load("ohe_encoder.pkl")
num_cols = joblib.load("num_cols.pkl")
cat_cols = joblib.load("cat_cols.pkl")

st.title("Career Path Predictor 🔮")
st.write("Enter your information below to get your recommended career.")
st.header("Your Scores:")

aptitude_score = st.slider("Aptitude Score", 0, 100, 50)
logical_reasoning_score = st.slider("Logical Reasoning Score", 0, 100, 50)
math_interest = st.slider("Math Interest (0-10)", 0, 10, 5)
coding_interest = st.slider("Coding Interest (0-10)", 0, 10, 5)
creativity_score = st.slider("Creativity (0-10)", 0, 10, 5)
communication_score = st.slider("Communication (0-10)", 0, 10, 5)
enjoys_research = st.slider("Research Interest (0-10)", 0, 10, 5)
enjoys_teaching = st.slider("Teaching Interest (0-10)", 0, 10, 5)

st.header("Other Information:")

favourite_subject = st.selectbox("Favourite Subject", [
    "maths", "physics", "biology", "art",
    "computer_science", "commerce", "english", "science"
])

prefers_team_or_solo = st.selectbox("Preferred Work Style", ["team", "solo"])

personality_type = st.selectbox("Personality Type", ["introvert", "extrovert", "ambivert"])
# Numeric values into array
num_values = np.array([[aptitude_score, logical_reasoning_score, math_interest,
                        coding_interest, creativity_score, communication_score,
                        enjoys_research, enjoys_teaching]])

# Categorical values into list then array
cat_values = pd.DataFrame([[favourite_subject, prefers_team_or_solo, personality_type]],
                          columns=cat_cols)

# Apply OneHotEncoder
cat_encoded = ohe.transform(cat_values)

# Final feature vector
final_input = np.hstack([num_values, cat_encoded])
if st.button("Predict Career"):
    prediction = model.predict(final_input)[0]
    st.success(f"🎯 Recommended Career: **{prediction}**")
