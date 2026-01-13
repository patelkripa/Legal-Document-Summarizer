import os
import re
import spacy
import pdfplumber
import streamlit as st
from transformers import pipeline, AutoModelForSeq2SeqLM, AutoTokenizer

# --------------------------
# Streamlit UI
# --------------------------
st.title("📝 Legal Document Analyzer")
st.markdown("Upload a PDF to extract summaries, key clauses, and named entities.")

# File uploader
pdf_file = st.file_uploader("Upload a PDF", type="pdf")

# --------------------------
# Load Models
# --------------------------
@st.cache_resource
def load_models():
    SAVE_DIR = "./models"
    os.makedirs(SAVE_DIR, exist_ok=True)

    # spaCy
    spacy_model_path = os.path.join(SAVE_DIR, "spacy_model")
    if not os.path.exists(spacy_model_path):
        nlp = spacy.load("en_core_web_sm")
        nlp.to_disk(spacy_model_path)
    else:
        nlp = spacy.load(spacy_model_path)

    # BART summarizer
    bart_model_path = os.path.join(SAVE_DIR, "bart_model")
    if not os.path.exists(bart_model_path):
        summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
        summarizer.model.save_pretrained(bart_model_path)
        summarizer.tokenizer.save_pretrained(bart_model_path)
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(bart_model_path)
        tokenizer = AutoTokenizer.from_pretrained(bart_model_path)
        summarizer = pipeline("summarization", model=model, tokenizer=tokenizer)

    return nlp, summarizer

nlp, summarizer = load_models()

# --------------------------
# Analysis Function
# --------------------------
def analyze_pdf(pdf_file):
    # Read PDF
    text = ""
    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"

    # Summarization helper
    def split_text(text, max_len=1024):
        sentences = text.split(". ")
        chunks, current_chunk = [], ""
        for sentence in sentences:
            if len(current_chunk) + len(sentence) < max_len:
                current_chunk += sentence + ". "
            else:
                chunks.append(current_chunk.strip())
                current_chunk = sentence + ". "
        if current_chunk:
            chunks.append(current_chunk.strip())
        return chunks

    # Summarize
    chunks = split_text(text)
    summaries = []
    for chunk in chunks[:5]:  # limit for demo
        summary = summarizer(chunk, max_length=150, min_length=50, do_sample=False)
        summaries.append(summary[0]["summary_text"])
    final_summary = "\n".join(summaries)

    # Clause extraction
    clause_keywords = [
        "confidentiality", "termination", "governing law",
        "liability", "indemnification", "dispute resolution",
        "intellectual property", "force majeure"
    ]
    clause_data = ""
    for keyword in clause_keywords:
        pattern = re.compile(rf"([^.]*{keyword}[^.]*\.)", re.IGNORECASE)
        matches = pattern.findall(text)
        if matches:
            clause_data += f"\n🔸 {keyword.upper()} CLAUSE(S):\n"
            for match in matches:
                clause_data += "– " + match.strip() + "\n"

    # Named Entity Recognition
    doc = nlp(text)
    entities = ""
    for ent in doc.ents:
        if ent.label_ in ["ORG", "PERSON", "DATE", "MONEY"]:
            entities += f"{ent.text} → {ent.label_}\n"

    return final_summary, clause_data, entities

# --------------------------
# Run Analysis
# --------------------------
if pdf_file:
    if st.button("Analyze Document"):
        with st.spinner("Processing PDF..."):
            summary, clauses, entities = analyze_pdf(pdf_file)
        st.subheader("🧠 Summary")
        st.write(summary)
        st.subheader("📌 Key Clauses")
        st.write(clauses if clauses else "No key clauses found.")
        st.subheader("🔍 Named Entities")
        st.write(entities if entities else "No named entities found.")
