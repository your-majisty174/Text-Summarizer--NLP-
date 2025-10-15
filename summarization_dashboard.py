import streamlit as st
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from collections import Counter
import re
import matplotlib.pyplot as plt
import nltk
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

from io import BytesIO

from transformers import pipeline
from datasets import load_dataset
from rouge_score import rouge_scorer

# -------------------------------
# Download NLTK Data (only once)
# -------------------------------
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

STOPWORDS = set(stopwords.words('english'))
scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

# -------------------------------
# Helper Functions
# -------------------------------
def clean_text(text):
    text = text.replace('\n', ' ')
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def sentence_scores_by_frequency(text):
    text = clean_text(text)
    sentences = sent_tokenize(text)
    words = [w.lower() for w in word_tokenize(text) if w.isalpha()]
    words = [w for w in words if w not in STOPWORDS]
    freq = Counter(words)
    max_freq = max(freq.values()) if freq else 1
    for w in freq:
        freq[w] /= max_freq
    sent_scores = {}
    for i, s in enumerate(sentences):
        s_words = [w.lower() for w in word_tokenize(s) if w.isalpha()]
        score = sum(freq.get(w, 0) for w in s_words)
        if len(s_words) > 0:
            score /= len(s_words) ** 0.2
        sent_scores[i] = score
    return sentences, sent_scores

def extractive_summary(text, n_sentences=3):
    sentences, scores = sentence_scores_by_frequency(text)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n_sentences]
    ranked_idx = sorted([r[0] for r in ranked])
    summary = ' '.join([sentences[i] for i in ranked_idx])
    return summary

def evaluate_summary(reference, generated):
    scores = scorer.score(reference, generated)
    return {k: round(v.fmeasure, 3) for k, v in scores.items()}

# -------------------------------
# Streamlit App Layout
# -------------------------------
st.set_page_config(page_title="Summarization Dashboard", layout="wide")
st.title("📰 Text Summarization Dashboard")
st.markdown("Compare **extractive** (frequency-based) vs **abstractive** (BART) summarization techniques.")

# Model Load (cache to speed up)
@st.cache_resource
def load_summarizer():
    return pipeline("summarization", model="facebook/bart-large-cnn")

summarizer = load_summarizer()

# -------------------------------
# Input Section
# -------------------------------
st.sidebar.header("📥 Input Options")
choice = st.sidebar.radio("Choose Input Type", ["Paste Text", "Use CNN/DailyMail Sample"])

if choice == "Paste Text":
    text_input = st.text_area("Enter or paste an article:", height=300, placeholder="Paste your text here...")
else:
    st.info("Loading a small sample from CNN/DailyMail dataset...")
    dataset = load_dataset("cnn_dailymail", "3.0.0", split="test[:1%]")
    text_input = dataset[0]['article']
    reference = dataset[0]['highlights']
    st.text_area("Sample Article:", text_input[:1000] + "...", height=250)
    st.text_area("Reference Summary:", reference, height=150)

# -------------------------------
# Controls
# -------------------------------
col1, col2, col3 = st.columns(3)
num_sentences = col1.slider("Number of sentences (extractive)", 2, 7, 3)
run_extractive = col2.button("Run Extractive Summary")
run_abstractive = col3.button("Run Abstractive Summary")

# -------------------------------
# Run Extractive Summary
# -------------------------------
if run_extractive and text_input.strip():
    with st.spinner("Generating extractive summary..."):
        ext_summary = extractive_summary(text_input, num_sentences)
        sentences, sent_scores = sentence_scores_by_frequency(text_input)
        scores_list = [sent_scores[i] for i in range(len(sentences))]

        st.subheader("🟢 Extractive Summary")
        st.write(ext_summary)

        if choice == "Use CNN/DailyMail Sample":
            st.subheader("📊 ROUGE Scores (Extractive)")
            st.json(evaluate_summary(reference, ext_summary))

        # Plot sentence importance
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar(range(len(scores_list)), scores_list)
        ax.set_xlabel("Sentence Index")
        ax.set_ylabel("Importance Score")
        ax.set_title("Sentence Importance (Frequency-based)")
        st.pyplot(fig)

# -------------------------------
# Run Abstractive Summary
# -------------------------------
if run_abstractive and text_input.strip():
    with st.spinner("Generating abstractive summary (BART)..."):
        abs_summary = summarizer(text_input, max_length=130, min_length=30, do_sample=False)[0]['summary_text']

        st.subheader("🔵 Abstractive Summary (BART)")
        st.write(abs_summary)

        if choice == "Use CNN/DailyMail Sample":
            st.subheader("📊 ROUGE Scores (Abstractive)")
            st.json(evaluate_summary(reference, abs_summary))

st.markdown("---")
st.caption("Built with Streamlit + Transformers + NLTK + ROUGE.")
