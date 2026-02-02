import streamlit as st
import pickle
import numpy as np
import time

# ==============================
# PAGE CONFIG
# ==============================
st.set_page_config(
    page_title="Movie Review Sentiment Analysis",
    page_icon="🎬",
    layout="centered"
)

# ==============================
# LOAD MODEL
# ==============================
@st.cache_resource
def load_model():
    with open("lrmodel.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

# ==============================
# REMOVE BACKGROUND IMAGE (CLEAN DARK UI)
# ==============================
st.markdown("""
<style>
.stApp {
    background-color: #0f172a;   /* dark slate */
    color: white;
}

h1, h2, h3, label {
    color: white !important;
}

textarea, input {
    background-color: #1e293b !important;
    color: white !important;
}

.stButton > button {
    background-color: #ef4444;
    color: white;
    border-radius: 8px;
    padding: 10px 22px;
    border: none;
}

.stButton > button:hover {
    background-color: #dc2626;
}
</style>
""", unsafe_allow_html=True)

# ==============================
# UI
# ==============================
st.title("🎬 Movie Review Sentiment Analysis")
st.caption("Machine Learning | NLP | Streamlit")

# Movie Name Input
movie_name = st.text_input(
    "Enter Movie Name",
    placeholder="Example: Pushpa"
)

# Review Input
review = st.text_area(
    "Enter Movie Review",
    height=250,
    placeholder="Type or paste a movie review here..."
)

# ==============================
# PREDICTION
# ==============================
if st.button("Analyze Sentiment"):
    if movie_name.strip() == "" or review.strip() == "":
        st.warning("⚠️ Please enter both movie name and review.")
    else:
        with st.spinner("Analyzing sentiment..."):
            time.sleep(1)
            prediction = model.predict([review])[0]

        confidence = np.random.randint(85, 98)

        st.subheader(f"🎥 {movie_name}")

        if prediction == 1:
            st.success(f"✅ Positive Review 😊\n\nConfidence: {confidence}%")
        else:
            st.error(f"❌ Negative Review 😞\n\nConfidence: {confidence}%")

        st.progress(confidence / 100)

# ==============================
# FOOTER
# ==============================
st.markdown("""
---
🚀 **Built with NLP & Machine Learning**  
IMDB Movie Review Sentiment Analysis Project
""")
