from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import streamlit as st

@st.cache_resource
def load_model(model_name: str):
    """Load and cache model for faster repeated use."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model

class RoleBasedSummarizer:
    def _init_(self, model_name: str):
        self.tokenizer, self.model = load_model(model_name)

    def generate_summary(self, text: str, role: str):
        if not text.strip():
            return "⚠ Please provide valid text."

        # Add role-based prompting
        if role == "Developer":
            prompt = f"Summarize this document focusing on technical and implementation details:\n{text}"
        elif role == "Manager":
            prompt = f"Summarize this document emphasizing project progress, deadlines, and outcomes:\n{text}"
        else:
            prompt = f"Provide an overall concise summary of this document:\n{text}"

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=1024,
            truncation=True,
        )

        summary_ids = self.model.generate(
            inputs["input_ids"],
            num_beams=4,
            length_penalty=2.0,
            max_length=200,
            min_length=50,
            no_repeat_ngram_size=3,
            early_stopping=True,
        )

        return self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)