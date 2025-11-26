import streamlit as st
from transformers import BartTokenizer, BartForConditionalGeneration, GenerationConfig
import torch
import pdfplumber
import re

# -------------------- CONFIG --------------------
st.set_page_config(page_title="Role-Based Summarizer", page_icon="🧠", layout="wide")

MODEL_NAME = "Pallavi-KU/Finetuned-Bart-Chunks"

@st.cache_resource
def load_model():
    from transformers import BartConfig, GenerationConfig

    tokenizer = BartTokenizer.from_pretrained(MODEL_NAME)

    # Load config safely, ignoring invalid generation_config
    config = BartConfig.from_pretrained(MODEL_NAME)

    # ✅ Patch missing fields
    config.early_stopping = True
    config.decoder_start_token_id = tokenizer.bos_token_id
    config.bos_token_id = tokenizer.bos_token_id
    config.eos_token_id = tokenizer.eos_token_id
    config.pad_token_id = tokenizer.pad_token_id

    # Load model with corrected config
    model = BartForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        config=config,
        ignore_mismatched_sizes=True
    )

    # ✅ Define clean generation config
    gen_config = GenerationConfig(
        max_length=200,
        min_length=30,
        num_beams=4,
        length_penalty=2.0,
        early_stopping=True,
        decoder_start_token_id=tokenizer.bos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    model.generation_config = gen_config

    return tokenizer, model


# -------------------- PDF TEXT EXTRACTION --------------------
def extract_text_from_pdf(uploaded_pdf):
    text = ""
    with pdfplumber.open(uploaded_pdf) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text.strip()


# -------------------- Sentence Completion Helper --------------------
def finalize_summary(text: str) -> str:
    """
    Ensures the summary ends with a complete sentence.
    If the model stops mid-sentence, trims to the last full stop.
    """
    if not text:
        return text.strip()

    text = text.strip()

    # If it already ends properly, return as is
    if text.endswith(('.', '!', '?')):
        return text

    # Find last proper punctuation
    last_punc = max(text.rfind('.'), text.rfind('!'), text.rfind('?'))
    if last_punc != -1 and last_punc > len(text) * 0.3:  # avoid over-trimming short text
        return text[:last_punc + 1].strip()

    # If no punctuation found, just return the text as is
    return text


# -------------------- SUMMARY GENERATION --------------------
def generate_role_summary(text, role):
    tokenizer, model = load_model()

    # 💡 The model was fine-tuned to expect this structure
    prompt = f"Summarize the following report from the {role} perspective:\n\n{text.strip()}\n\nSummary:"

    # Tokenize input
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=1024
    )

    # Generate summary
    with torch.no_grad():
        summary_ids = model.generate(
            inputs["input_ids"],
            num_beams=5,
            max_length=380,          # 🧠 slightly longer output
            min_length=80,
            length_penalty=1.9,
            repetition_penalty=2.3,  # 🚫 reduce repetition
            no_repeat_ngram_size=3,
            early_stopping=True
        )

    # Decode and clean
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True).strip()

    if summary.lower().startswith("summary"):
        summary = summary.split(":", 1)[-1].strip()

    # ✅ Ensure full sentence completion
    summary = finalize_summary(summary)

    return summary


# -------------------- UI --------------------
st.title("🧠 Role-Based Summarizer")
st.write("Upload a PDF or paste text below to get summaries tailored for *Developers*, *Managers*, or an *Overall* audience.")

with st.sidebar:
    st.header("⚙ Model Settings")
    st.text_input("Using Model:", MODEL_NAME, disabled=True)
    st.caption("✅ Model is public and loaded directly from Hugging Face.")

uploaded_pdf = st.file_uploader("📎 Upload PDF File", type=["pdf"])
text_input = st.text_area("✏ Or paste text manually:", height=200, placeholder="Paste or type your content here...")

role = st.selectbox("🎯 Choose Role Perspective:", ["Developer", "Manager", "Overall"], index=2)

if st.button("🚀 Generate Summary"):
    if not uploaded_pdf and not text_input.strip():
        st.warning("⚠ Please upload a PDF or enter text first.")
    else:
        st.info("⏳ Generating your summary, please wait...")

        text = extract_text_from_pdf(uploaded_pdf) if uploaded_pdf else text_input.strip()

        if not text:
            st.error("❌ No readable text found in the PDF.")
        else:
            summary = generate_role_summary(text, role)
            st.success(f"📝 *{role} Summary:*")
            st.write(summary)

            with st.expander("🔍 View Full Extracted Text"):
                st.text_area("Extracted Content:", text, height=250)
