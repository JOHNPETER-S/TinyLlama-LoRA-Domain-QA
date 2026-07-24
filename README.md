# Fine-Tuning TinyLlama with LoRA for Domain-Specific Question Answering

## Overview

This project fine-tunes the **TinyLlama-1.1B Chat** language model using **LoRA (Low-Rank Adaptation)** and **PEFT (Parameter-Efficient Fine-Tuning)** for domain-specific question answering in **Machine Learning and Data Science**.

Instead of fine-tuning all parameters of the language model, LoRA introduces a small number of trainable parameters, making the training process more memory-efficient and suitable for limited GPU environments such as Google Colab.

The project implements an end-to-end pipeline including dataset preprocessing, chat formatting, tokenization, LoRA configuration, model fine-tuning, evaluation, and comparison with the original TinyLlama model.

---

## Features

- Fine-tuning of TinyLlama-1.1B-Chat
- Parameter-efficient training using LoRA
- Machine Learning domain-specific Q&A dataset
- Hugging Face Transformers and PEFT integration
- GPU training using Google Colab
- Train/test dataset splitting
- Model evaluation using loss and perplexity
- Base model vs fine-tuned model comparison
- LoRA adapter saving for future inference

---

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- PEFT
- LoRA
- TinyLlama-1.1B
- Pandas
- Google Colab

---

## Model

The base model used in this project is:

**TinyLlama/TinyLlama-1.1B-Chat-v1.0**

TinyLlama is a compact language model with approximately 1.1 billion parameters, making it suitable for experimenting with LLM fine-tuning on limited computational resources.

---

## Dataset

The model is fine-tuned using a Machine Learning Question-Answering dataset.

The dataset contains questions and answers related to Machine Learning concepts and is converted into TinyLlama's conversational chat format before training.

Example:

Question:

What is overfitting in machine learning?

Answer:

Overfitting occurs when a machine learning model learns the training data too closely, including noise, and performs poorly on unseen data.

The dataset is divided into training and evaluation sets before fine-tuning.

---

## LoRA Configuration

LoRA is used to reduce the number of trainable parameters.

The adapters are applied to the attention projection layers:

- `q_proj`
- `k_proj`
- `v_proj`
- `o_proj`

Example configuration:

```python
LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj"
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
) ```
---

##How To Run

#Clone The Repository
git clone <your-repository-url>
cd TinyLlama-LoRA-Domain-QA

#Install dependencies
pip install transformers datasets peft accelerate trl torch


##Project Workflow

Machine Learning Q&A Dataset
            |
            v
     Data Preprocessing
            |
            v
      Chat Formatting
            |
            v
        Tokenization
            |
            v
 TinyLlama-1.1B Base Model
            |
            v
       LoRA / PEFT
            |
            v
       Fine-Tuning
            |
            v
        Evaluation
            |
            v
 Base vs Fine-Tuned Comparison



