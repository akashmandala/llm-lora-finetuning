# -----------------------------
# Imports
# -----------------------------
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Trainer,
    TrainingArguments
)
from datasets import load_dataset
from peft import LoraConfig, get_peft_model

# -----------------------------
# Step 3: Load model & tokenizer
# -----------------------------
model_name = "google/flan-t5-small"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

print("✅ Model and tokenizer loaded successfully")

# -----------------------------
# Step 4: Load dataset
# -----------------------------
dataset = load_dataset("json", data_files="data/train.json")

# -----------------------------
# Step 4: Tokenization function
# -----------------------------
def preprocess(example):
    prompt = example["instruction"]
    target = example["output"]

    model_inputs = tokenizer(
        prompt,
        truncation=True,
        padding="max_length",
        max_length=256
    )

    labels = tokenizer(
        target,
        truncation=True,
        padding="max_length",
        max_length=256
    )

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

tokenized_dataset = dataset.map(preprocess)

print("✅ Tokenization completed")

# -----------------------------
# Step 5: Configure & apply LoRA
# -----------------------------
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q", "v"],
    lora_dropout=0.05,
    bias="none",
    task_type="SEQ_2_SEQ_LM"
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# -----------------------------
# Step 6: Training configuration
# -----------------------------
training_args = TrainingArguments(
    output_dir="./finetuned_model",
    per_device_train_batch_size=2,
    num_train_epochs=3,
    learning_rate=2e-4,
    logging_steps=5,
    save_strategy="epoch",
    report_to="none"
)

# -----------------------------
# Step 6: Trainer
# -----------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"]
)

# -----------------------------
# Start training
# -----------------------------
trainer.train()

print("🎉 Training completed successfully")
