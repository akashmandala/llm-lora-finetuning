from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from peft import PeftModel

# -----------------------------
# Settings
# -----------------------------
BASE_MODEL = "google/flan-t5-small"
ADAPTER_PATH = "./finetuned_model/checkpoint-6"

# -----------------------------
# Load tokenizer (offline, from cache)
# -----------------------------
tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL,
    local_files_only=True
)

# -----------------------------
# Load base model (offline, from cache)
# -----------------------------
base_model = AutoModelForSeq2SeqLM.from_pretrained(
    BASE_MODEL,
    local_files_only=True
)

# -----------------------------
# Load LoRA adapters
# -----------------------------
model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH
)

model.eval()

# -----------------------------
# Inference
# -----------------------------
prompt = (
    "In the context of machine learning and large language models, "
    "define LoRA (Low-Rank Adaptation). "
    "Answer in one clear sentence."
)



inputs = tokenizer(prompt, return_tensors="pt")

outputs = model.generate(
    **inputs,
    max_new_tokens=60,
    temperature=0.3,
    do_sample=False
)


print("🧠 Model response:")
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
