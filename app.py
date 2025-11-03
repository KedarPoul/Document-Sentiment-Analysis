# app.py
import streamlit as st
import pickle
import nltk
import docx2txt
import PyPDF2
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
import os
import io

# -----------------------------------------------------
# Setup NLTK (for Render deployment)
# -----------------------------------------------------
nltk.data.path.append("/root/nltk_data")  # Render environment path
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)  # ✅ Fix for Render error
nltk.download("wordnet", quiet=True)
nltk.download("stopwords", quiet=True)

# -----------------------------------------------------
# Load Model and Vectorizer (from local models folder)
# -----------------------------------------------------
MODEL_PATH = os.path.join("models", "nb_model.pkl")
VECTORIZER_PATH = os.path.join("models", "tfidf_vectorizer.pkl")

try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(VECTORIZER_PATH, "rb") as f:
        tfidf = pickle.load(f)
except Exception as e:
    st.error(f"❌ Error loading model/vectorizer: {e}")
    st.stop()


# -----------------------------------------------------
# Text Preprocessing
# -----------------------------------------------------
def preprocess_input_text(text):
    """Clean and preprocess input text."""
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words("english"))
    tokens = [
        lemmatizer.lemmatize(w.lower())
        for w in word_tokenize(text)
        if w.isalpha() and w.lower() not in stop_words
    ]
    return " ".join(tokens)


# -----------------------------------------------------
# File Reader
# -----------------------------------------------------
def extract_text_from_file(uploaded_file):
    """Extract text from txt, docx, or pdf file."""
    file_type = uploaded_file.name.split(".")[-1].lower()

    try:
        if file_type == "txt":
            return uploaded_file.read().decode("utf-8", errors="ignore")

        elif file_type == "docx":
            return docx2txt.process(uploaded_file)

        elif file_type == "pdf":
            reader = PyPDF2.PdfReader(uploaded_file)
            text = ""
            for page in reader.pages:
                text += page.extract_text() or ""
            return text

        else:
            st.error("⚠️ Unsupported file type. Please upload TXT, DOCX, or PDF.")
            return None
    except Exception as e:
        st.error(f"Error reading file: {e}")
        return None


# -----------------------------------------------------
# Sentiment Prediction
# -----------------------------------------------------
def predict_sentiment(text):
    """Predict sentiment using the trained model."""
    clean_text = preprocess_input_text(text)
    X = tfidf.transform([clean_text])
    pred = model.predict(X)[0]
    prob = model.predict_proba(X)[0].max()
    sentiment = "Positive 😀" if pred == 1 else "Negative 😞"
    return sentiment, round(prob, 3)


# -----------------------------------------------------
# Streamlit UI
# -----------------------------------------------------
st.set_page_config(
    page_title="Document Sentiment Analysis", page_icon="📄", layout="wide"
)

st.title("📄 Document Sentiment Analysis Using Opinion Mining")
st.markdown(
    "Upload a **text document** (TXT, DOCX, or PDF) or type your review below to analyze sentiment."
)

# Quick NLTK Setup Check
st.info("✅ NLTK resources loaded successfully!")

# ---- File Upload Section ----
uploaded_file = st.file_uploader("Upload your document", type=["txt", "docx", "pdf"])

# ---- Text Input Section ----
user_text = st.text_area("Or manually enter your text here:")

# ---- Analyze Button ----
if st.button("Analyze Sentiment"):
    text = None

    if uploaded_file is not None:
        text = extract_text_from_file(uploaded_file)
    elif user_text.strip():
        text = user_text.strip()

    if text:
        with st.spinner("Analyzing sentiment..."):
            sentiment, confidence = predict_sentiment(text)
        st.success(f"**Sentiment:** {sentiment}")
        st.info(f"**Confidence Score:** {confidence}")
    else:
        st.warning("⚠️ Please upload a file or enter text to analyze.")

# ---- Footer ----
st.markdown("---")
st.caption(
    "Developed by **Kedar Vilas Poul** | Document Sentiment Analysis Using Opinion Mining (2025)"
)
