import streamlit as st
import sys, os
import PyPDF2
from transformers import pipeline
from io import BytesIO

# ---- Path Setup ----
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.ner_extract import extract_entities

# ---- Load Fine-tuned Summarizer ----
@st.cache_resource
def load_summarizer():
    model_path = os.path.abspath("models/summarizer")
    summarizer = pipeline("summarization", model=model_path, tokenizer=model_path)
    return summarizer

summarizer = load_summarizer()

# ---- Streamlit Page Config ----
st.set_page_config(
    page_title="🧠 MediScan - AI Medical Analyzer",
    layout="wide",
    page_icon="🩺",
)

# ---- CSS Styling ----
st.markdown(
    """
    <style>
        .title { font-size: 2.2rem; color: #2b8a3e; font-weight: 700; }
        .subtitle { font-size: 1.1rem; color: #444; }
        .summary-box {
            background-color: #f0fdf4; border-left: 6px solid #16a34a;
            padding: 15px 20px; border-radius: 8px; margin-top: 10px;
        }
        .entity-box {
            background-color: #eff6ff; border-left: 6px solid #2563eb;
            padding: 15px 20px; border-radius: 8px; margin-top: 10px;
        }
        .stButton button {
            background-color: #2b8a3e;
            color: white;
            border-radius: 8px;
            font-weight: 600;
            border: none;
            transition: all 0.2s ease-in-out;
        }
        .stButton button:hover {
            background-color: #2563eb;
            transform: scale(1.02);
        }
    </style>
    """,
    unsafe_allow_html=True
)

# ---- Title ----
st.markdown('<H class="title">🧠 MediScan - AI Medical Report Analyzer</H>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Upload a report or paste medical text to extract entities and generate a summary.</p>', unsafe_allow_html=True)
st.divider()

# ---- Initialize Session State ----
if "analysis_done" not in st.session_state:
    st.session_state.analysis_done = False
    st.session_state.summary = ""
    st.session_state.entities = []
    st.session_state.text_input = ""

# ---- Upload / Input Section ----
if not st.session_state.analysis_done:
    col1, col2 = st.columns(2)

    with col1:
        uploaded_file = st.file_uploader("📂 Drag & drop or browse your report (PDF/TXT)", type=["pdf", "txt"])

    with col2:
        manual_input = st.text_area("✍️ Or paste medical text here:", height=180)

    input_text = ""

    if uploaded_file:
        if uploaded_file.name.endswith(".pdf"):
            pdf_reader = PyPDF2.PdfReader(uploaded_file)
            input_text = "\n".join(page.extract_text() for page in pdf_reader.pages if page.extract_text())
        elif uploaded_file.name.endswith(".txt"):
            input_text = uploaded_file.read().decode("utf-8")
    elif manual_input.strip():
        input_text = manual_input.strip()

    # ---- Analyze Button ----
    if st.button("🚀 Analyze Report", use_container_width=True):
        if input_text:
            with st.spinner("Analyzing your report... please wait ⏳"):
                entities = extract_entities(input_text)
                chunks = [input_text[i:i + 1000] for i in range(0, len(input_text), 1000)]
                summaries = summarizer(chunks, max_length=120, min_length=30, do_sample=False)
                final_summary = " ".join([s["summary_text"] for s in summaries])

            # Save state and rerun immediately
            st.session_state.analysis_done = True
            st.session_state.summary = final_summary
            st.session_state.entities = entities
            st.session_state.text_input = input_text
            st.rerun()
        else:
            st.warning("⚠️ Please upload or enter medical text before analyzing.")

# ---- Results Section ----
else:
    st.subheader("🧾 Extracted Information")
    col_summary, col_entities = st.columns([2, 1])

    with col_summary:
        st.markdown("### 🩺 Summary")
        st.markdown(f"<div class='summary-box'>{st.session_state.summary}</div>", unsafe_allow_html=True)

        summary_file = BytesIO(st.session_state.summary.encode("utf-8"))
        st.download_button(
            label="💾 Download Summary",
            data=summary_file,
            file_name="medical_summary.txt",
            mime="text/plain",
            use_container_width=True,
        )

    with col_entities:
        st.markdown("### 🧬 Extracted Entities")
        if st.session_state.entities:
            for e in st.session_state.entities:
                st.markdown(
                    f"<div class='entity-box'><b>{e['entity_group']}</b> → {e['word']} "
                    f"<br><span style='font-size:0.9em;color:#666;'>(Confidence: {e['score']:.2f})</span></div>",
                    unsafe_allow_html=True,
                )
        else:
            st.info("No entities found in this report.")

    st.divider()
    st.markdown("### Navigation")
    st.caption("Click below to go back and upload another report.")
    if st.button("🔙 Back to Upload", use_container_width=True):
        st.session_state.analysis_done = False
        st.rerun()
