import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel

st.set_page_config(page_title="LoRA LLM Demo", layout="centered")

st.title("🧠 LoRA Fine-tuned LLM Demo")
st.write("Ask any question related to AI / ML")

BASE_MODEL = "google/flan-t5-small"
ADAPTER_PATH = "./finetuned_model/checkpoint-6"

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        local_files_only=True
    )
    base_model = AutoModelForSeq2SeqLM.from_pretrained(
        BASE_MODEL,
        local_files_only=True
    )
    model = PeftModel.from_pretrained(
        base_model,
        ADAPTER_PATH
    )
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

user_input = st.text_area("Enter your question:", height=100)

if st.button("Ask"):
    if user_input.strip() == "":
        st.warning("Please enter a question")
    else:
        inputs = tokenizer(user_input, return_tensors="pt")
        outputs = model.generate(
            **inputs,
            max_new_tokens=80,
            temperature=0.3,
            do_sample=False
        )
        answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
        st.success("Model Answer:")
        st.write(answer)
