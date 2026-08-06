import streamlit as st
import pickle
import re

# 1. Load the saved models
# We use st.cache_resource to load them once and keep them in memory for speed
@st.cache_resource
def load_models():
    try:
        with open('tfidf_vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        with open('model.pkl', 'rb') as f:
            model = pickle.load(f)
        return vectorizer, model
    except FileNotFoundError:
        return None, None

vectorizer, model = load_models()

# 2. Define the preprocessing function (must match the training step)
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text) # Remove punctuation
    return text

# 3. Streamlit App Interface
st.title("📰 Fake News Detector")
st.write("Enter a news article below to check if it is **REAL** or **FAKE**.")

# Check if models loaded successfully
if vectorizer is None or model is None:
    st.error("Error: Model files not found! Please make sure 'tfidf_vectorizer.pkl' and 'model.pkl' are in the same directory.")
else:
    # Text Input Area
    news_text = st.text_area("Paste News Text Here:", height=200)

    # Prediction Button
    if st.button("Analyze News"):
        if news_text.strip():
            # Process and Predict
            clean_text = preprocess_text(news_text)
            vec_text = vectorizer.transform([clean_text])
            prediction = model.predict(vec_text)[0]
            
            # Display Result
            st.subheader("Result:")
            if prediction == 'REAL':
                st.success(f"✅ The news is likely **{prediction}**.")
            else:
                st.error(f"🚨 The news is likely **{prediction}**.")
        else:
            st.warning("Please enter some text to analyze.")

# Footer
st.markdown("---")
st.caption("Built with Streamlit & Scikit-learn")