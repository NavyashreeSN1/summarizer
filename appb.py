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

    # ✅ Patch missing fields (ensure decoder/bos/eos/pad tokens and early_stopping)
    config.early_stopping = True
    config.decoder_start_token_id = getattr(tokenizer, "bos_token_id", None)
    config.bos_token_id = getattr(tokenizer, "bos_token_id", None)
    config.eos_token_id = getattr(tokenizer, "eos_token_id", None)
    config.pad_token_id = getattr(tokenizer, "pad_token_id", None)

    # Load model with corrected config
    model = BartForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        config=config,
        ignore_mismatched_sizes=True
    )

    # ✅ Define a conservative default generation config attached to the model
    gen_config = GenerationConfig(
        max_length=400,
        min_length=60,
        num_beams=5,
        length_penalty=1.6,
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


# -------------------- Prompt templates --------------------
ROLE_PROMPTS = {
    "Developer": (
        "You are a software engineer writing a concise developer-focused summary.\n"
        "Highlight technical progress, debugging & fixes, performance (latency, accuracy), "
        "deployment changes, APIs, test coverage, and next-step technical priorities.\n"
        "Avoid managerial details like budgets or stakeholder communications.\n\n"
    ),
    "Manager": (
        "You are a project manager writing a concise manager-focused summary.\n"
        "Emphasize milestones, timelines, budget or cost notes, team morale, risk status, "
        "and actions planned. Avoid deep technical implementation specifics.\n\n"
    ),
    "Overall": (
        "You are preparing an executive-level overall summary.\n"
        "Provide a balanced overview that combines both technical achievements and managerial outcomes. "
        "Mention system performance (accuracy, latency), major milestones, cost or budget efficiency, "
        "team productivity, and risk management. Summarize key takeaways and priorities for the next phase. "
        "Write in a polished, complete, and professional tone suitable for reporting to senior stakeholders.\n\n"
    )
}


# -------------------- Post-processing helpers --------------------
_SENTENCE_END_RE = re.compile(r'[.!?]["\']?$')

def finalize_summary(text: str) -> str:
    """
    Ensure the summary ends on a complete sentence. If the model output
    ends mid-sentence, trim back to the last full sentence boundary (., !, ?).
    If no sentence boundary exists, return the original trimmed text.
    """
    if not text:
        return text
    text = text.strip()

    # If it already ends with sentence-ending punctuation, return as-is
    if _SENTENCE_END_RE.search(text[-2:]):
        return text

    # Find last sentence end punctuation
    idx_period = text.rfind('.')
    idx_excl = text.rfind('!')
    idx_q = text.rfind('?')
    last_idx = max(idx_period, idx_excl, idx_q)

    if last_idx != -1 and last_idx > len(text) * 0.2:  # ensure we don't trim to nothing
        trimmed = text[: last_idx + 1].strip()
        return trimmed

    # fallback: try splitting by newline and take last full-looking line
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if _SENTENCE_END_RE.search(ln[-2:]):
            return ln

    # nothing found — return the original text (still trimmed)
    return text


# -------------------- SUMMARY GENERATION --------------------
def generate_role_summary(text, role):
    tokenizer, model = load_model()

    # Build strengthened role-specific prompt
    role_instruction = ROLE_PROMPTS.get(role, ROLE_PROMPTS["Overall"])
    prompt = (
        f"### ROLE: {role.upper()} ###\n"
        + role_instruction
        + "Source Document:\n"
        + text.strip()
        + "\n\nSummary:"
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=1024
    )

    # Use generation parameters that favor coherent, complete sentences
    gen_cfg = model.generation_config
    with torch.no_grad():
        summary_ids = model.generate(
            inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            num_beams=gen_cfg.num_beams if getattr(gen_cfg, "num_beams", None) else 5,
            max_length=420,                # allow slightly longer outputs for completeness
            min_length=80,                 # ensure a detailed summary
            length_penalty=1.5,
            early_stopping=True,
            repetition_penalty=2.2,
            no_repeat_ngram_size=3,
            do_sample=False,               # deterministic output
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True).strip()

    # Remove any leading "Summary:" tokens the model might repeat
    if summary.lower().startswith("summary"):
        summary = summary.split(":", 1)[-1].strip()

    # Finalize to end on a full sentence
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
