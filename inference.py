from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# Load model
MODEL_PATH = "saved_model"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

model.eval()

labels = {
    0: "Negative 😞",
    1: "Positive 😊"
}


def predict(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.softmax(outputs.logits, dim=1)

    confidence, prediction = torch.max(probs, dim=1)

    return labels[prediction.item()], confidence.item()


if __name__ == "__main__":

    review = input("Enter Review: ")

    sentiment, confidence = predict(review)

    print("\nPrediction :", sentiment)
    print("Confidence :", round(confidence * 100, 2), "%")