from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
import evaluate
import numpy as np

# ==========================================================
# Configuration
# ==========================================================

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 128

# ==========================================================
# Load Dataset
# ==========================================================

print("=" * 60)
print("Loading IMDb Dataset...")
print("=" * 60)

dataset = load_dataset("imdb")

# ==========================================================
# Load Tokenizer
# ==========================================================

print("\nLoading Tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Tokenizer Loaded Successfully!")

# ==========================================================
# Tokenization
# ==========================================================

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
    )

print("\nTokenizing Dataset...")

tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True,
)

# ==========================================================
# Small Dataset for Faster Training
# ==========================================================

train_dataset = (
    tokenized_dataset["train"]
    .shuffle(seed=42)
    .select(range(5000))
)

eval_dataset = (
    tokenized_dataset["test"]
    .shuffle(seed=42)
    .select(range(1000))
)

# ==========================================================
# Load Model
# ==========================================================

print("\nLoading DistilBERT Model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)

print("Model Loaded Successfully!")

# ==========================================================
# Accuracy Metric
# ==========================================================

accuracy = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=1)
    return accuracy.compute(
        predictions=predictions,
        references=labels
    )

# ==========================================================
# Training Arguments
# ==========================================================

training_args = TrainingArguments(
    output_dir="results",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=2,
    weight_decay=0.01,
    logging_dir="logs",
    logging_steps=100,
    load_best_model_at_end=True,
)

# ==========================================================
# Trainer
# ==========================================================

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    compute_metrics=compute_metrics,
)

# ==========================================================
# Train Model
# ==========================================================

print("\nStarting Training...\n")

trainer.train()

# ==========================================================
# Evaluate Model
# ==========================================================

print("\nEvaluating Model...\n")

results = trainer.evaluate()

print(results)

# ==========================================================
# Save Model
# ==========================================================

trainer.save_model("saved_model")
tokenizer.save_pretrained("saved_model")

print("\n" + "=" * 60)
print("Training Completed Successfully!")
print("Model saved in 'saved_model/'")
print("=" * 60)