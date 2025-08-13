import streamlit as st
from transformers import pipeline
import warnings
warnings.filterwarnings("ignore")

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Text Summarization & Q&A",
    page_icon="📝",
    layout="wide"
)

# -----------------------------
# Load Models (Cached)
# -----------------------------
@st.cache_resource
def load_models():
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    qa_model = pipeline("question-answering", model="deepset/roberta-base-squad2")
    return summarizer, qa_model

summarizer, qa_model = load_models()

# -----------------------------
# Function to split text into chunks
# -----------------------------
def generate_chunks(inp_str):
    max_chunk = 500
    inp_str = inp_str.replace('.', '.<eos>').replace('?', '?<eos>').replace('!', '!<eos>')
    sentences = inp_str.split('<eos>')
    current_chunk = 0
    chunks = []
    for sentence in sentences:
        if len(chunks) == current_chunk + 1:
            if len(chunks[current_chunk]) + len(sentence.split(' ')) <= max_chunk:
                chunks[current_chunk].extend(sentence.split(' '))
            else:
                current_chunk += 1
                chunks.append(sentence.split(' '))
        else:
            chunks.append(sentence.split(' '))
    chunks = [' '.join(chunk) for chunk in chunks]
    return chunks

# -----------------------------
# Custom CSS
# -----------------------------
st.markdown("""
    <style>
    .stButton>button {
        color: white !important;
        background-color: #3b82f6 !important;
        border-radius: 8px !important;
        border: none !important;
        padding: 8px 16px !important;
        font-size: 16px !important;
        font-weight: bold !important;
        transition: all 0.3s ease-in-out;
    }
    .stButton>button:hover {
        background-color: #2563eb !important;
        transform: scale(1.05);
    }
    .stButton>button:active {
        background-color: #1d4ed8 !important;
        color: white !important;
    }
    </style>
""", unsafe_allow_html=True)

# -----------------------------
# App Layout
# -----------------------------
st.title("📝 Text Summarization & Question Answering")

# Session state for task
if "task" not in st.session_state:
    st.session_state.task = "Summarization"

# Session state for paragraph
if "paragraph" not in st.session_state:
    st.session_state.paragraph = ""

# Two-column layout
left_col, right_col = st.columns([1, 3])

# Left column: Task selection
with left_col:
    st.markdown("### Choose the operation:")
    if st.button("Summarization", key="sum_btn"):
        st.session_state.task = "Summarization"
    if st.button("Question Answering", key="qa_btn"):
        st.session_state.task = "Question Answering"

# Right column: Main content
with right_col:
    # Show current operation
    st.markdown(f"**📌 Current Operation:** {st.session_state.task}")

    # Paragraph input
    st.write("Paste your text below:")
    text_input = st.text_area("", height=200)

    if st.button("Save Paragraph"):
        st.session_state.paragraph = text_input.strip()
        if st.session_state.paragraph:
            st.success("Paragraph saved successfully!")
        else:
            st.warning("Please enter some text before saving.")

    # Summarization
    if st.session_state.task == "Summarization" and st.session_state.paragraph:
        st.subheader("Summarization Settings")
        min_len = st.slider("Minimum words in summary", 10, 100, 10)
        max_len = st.slider("Maximum words in summary", 50, 300, 50)

        if st.button("Summarize"):
            with st.spinner("Generating summary..."):
                chunks = generate_chunks(st.session_state.paragraph)
                results = summarizer(chunks, max_length=max_len, min_length=min_len, do_sample=False)
                summary = ' '.join([res['summary_text'] for res in results])
            st.success("Summary generated successfully!")
            st.subheader("📄 Summary Output:")
            st.write(summary)

    # Question Answering
    elif st.session_state.task == "Question Answering" and st.session_state.paragraph:
        question = st.text_input("Enter your question:")

        if st.button("Get Answer"):
            if question.strip():
                with st.spinner("Finding the answer..."):
                    result = qa_model(question=question, context=st.session_state.paragraph)
                st.success("Answer found!")
                st.subheader("💡 Answer:")
                st.write(result['answer'])
            else:
                st.warning("Please enter a question before getting the answer.")
