# ==========================================================
# train.py (Phase 2 - Data Preparation)
# ==========================================================

from collections import Counter
from datasets import load_dataset
from transformers import AutoTokenizer

# ==========================================================
# Step 1: Load IMDb Dataset
# ==========================================================

print("=" * 60)
print("Loading IMDb Dataset...")
print("=" * 60)

dataset = load_dataset("imdb")

print("\nDataset Information:")
print(dataset)

# ==========================================================
# Step 2: Preview Dataset
# ==========================================================

print("\nFirst Training Example:")
print(dataset["train"][0])

# ==========================================================
# Step 3: Check Class Balance
# ==========================================================

labels = dataset["train"]["label"]
class_counts = Counter(labels)

print("\nClass Distribution:")
print(class_counts)

print("\nLabel Meaning:")
print("0 -> Negative")
print("1 -> Positive")

# ==========================================================
# Step 4: Load DistilBERT Tokenizer
# ==========================================================

MODEL_NAME = "distilbert-base-uncased"

print("\nLoading Tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Tokenizer Loaded Successfully!")

# ==========================================================
# Step 5: Tokenization Function
# ==========================================================

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=128
    )

# ==========================================================
# Step 6: Tokenize Dataset
# ==========================================================

print("\nTokenizing Dataset...")

tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True
)

print("\nTokenization Completed!")

# ==========================================================
# Step 7: Create Train & Evaluation Sets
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
# Step 8: Display Dataset Information
# ==========================================================

print("\nTraining Samples :", len(train_dataset))
print("Evaluation Samples :", len(eval_dataset))

print("\nSample Tokenized Record:")
print(train_dataset[0])

print("\nPhase 2 (Data Preparation) Completed Successfully!")