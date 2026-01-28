🧠 LoRA Fine-Tuned LLM with Browser-Based Interface

This project demonstrates supervised fine-tuning of a Large Language Model (LLM) using LoRA (Low-Rank Adaptation) and deploying it as a browser-based application using Streamlit.

The goal of this project is to understand and implement parameter-efficient fine-tuning (PEFT) workflows used in real-world LLM systems.

🚀 Features

Supervised Fine-Tuning (SFT) of a pretrained LLM

Parameter-Efficient Fine-Tuning using LoRA (PEFT)

Hugging Face transformers + peft workflow

Browser-based Q&A interface using Streamlit

Clean GitHub repository with model artifacts excluded

Ready for cloud deployment (Google Cloud Run compatible)

🧠 Model Details

Base Model: google/flan-t5-small

Fine-Tuning Method: LoRA (Low-Rank Adaptation)

Task Type: Instruction-following / Question-Answering

Training Type: Supervised Fine-Tuning (SFT)

LoRA freezes the base model and trains only small adapter layers, significantly reducing memory and compute requirements.

📁 Project Structure
llm-lora-finetuning/
├── data/
│   └── train.json
├── train.py
├── infer.py
├── streamlitapp.py
├── requirements.txt
├── .gitignore
└── README.md


⚠️ Model checkpoints (finetuned_model/) are intentionally excluded from GitHub using .gitignore.

📊 Dataset Format (SFT)

The dataset follows a standard instruction–response format:

{
  "instruction": "Explain LoRA in simple terms.",
  "input": "",
  "output": "LoRA is a technique that fine-tunes large language models efficiently by updating only a small subset of parameters."
}


This format is widely used for instruction-tuning LLMs.

🏋️ Training the Model

To fine-tune the model using LoRA:

python train.py


What happens during training:

Base model parameters are frozen

LoRA adapters are trained

Adapter checkpoints are saved automatically

🔍 Inference (Command Line)

After training, run inference using:

python infer.py


This loads:

The base model

The trained LoRA adapters

Generates responses for test prompts

🌐 Browser-Based Interface (Streamlit)

Run the interactive web app locally:

python -m streamlit run streamlitapp.py


Then open in browser:

http://localhost:8501


Users can:

Enter a question

Click Ask

View the model’s response instantly

☁️ Deployment (Google Cloud Ready)

The application is designed to be deployed on Google Cloud Run using Docker.

High-level deployment flow:

Containerize the Streamlit app

Deploy container to Cloud Run

Access via public URL

Deployment instructions can be added in a future iteration.

🧪 Observations & Limitations

The base model (flan-t5-small) is lightweight and fast but limited in reasoning

Small fine-tuning datasets do not override pretrained knowledge

LoRA improves efficiency, not semantic knowledge from scratch

These behaviors are expected and reflect real-world ML constraints.

🏆 Key Learnings

Practical understanding of LoRA / PEFT

Difference between full fine-tuning and adapter-based tuning

Handling Hugging Face checkpoints correctly

Debugging real-world ML loading and deployment issues

Clean ML project structuring and Git practices

📌 Future Improvements

Use a larger base model (e.g., flan-t5-base)

Increase training data size

Add evaluation metrics (BLEU / ROUGE)

Deploy with GPU support

Improve UI and add conversation history

📄 Tech Stack

Python

PyTorch

Hugging Face Transformers

PEFT (LoRA)

Streamlit

Google Cloud (deployment ready)

👤 Author

Akash
B.Tech CSE | AI/ML & LLM Enthusiast
