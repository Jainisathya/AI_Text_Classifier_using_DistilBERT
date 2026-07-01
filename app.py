import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ==========================================
# Load Saved Model
# ==========================================

MODEL_PATH = "saved_model"

print("Loading model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

model.eval()

print("Model Loaded Successfully!")

# ==========================================
# Labels
# ==========================================

labels = {
    0: "Negative 😞",
    1: "Positive 😊"
}

# ==========================================
# Prediction Function
# ==========================================

def predict_sentiment(text):

    if text.strip() == "":
        return "Please enter a review.", ""

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=1)

    confidence, prediction = torch.max(probabilities, dim=1)

    sentiment = labels[prediction.item()]
    confidence = confidence.item() * 100

    return sentiment, f"{confidence:.2f}%"

# ==========================================
# Gradio Interface
# ==========================================

demo = gr.Interface(
    fn=predict_sentiment,

    inputs=gr.Textbox(
        lines=6,
        placeholder="Enter a movie review here...",
        label="Movie Review"
    ),

    outputs=[
        gr.Textbox(label="Predicted Sentiment"),
        gr.Textbox(label="Confidence Score")
    ],

    title="🎬 AI Movie Review Sentiment Analyzer",

    description="""
This application uses a fine-tuned **DistilBERT** model to classify movie
reviews into **Positive** or **Negative** sentiments.

Simply enter a review and click **Submit**.
""",

    examples=[
        ["This movie was absolutely amazing. I loved every minute of it."],
        ["Worst movie ever. Completely wasted my time."],
        ["Fantastic acting and excellent story."],
        ["The plot was boring and predictable."],
        ["I would definitely recommend this movie to everyone."]
    ],

    theme="soft",

    allow_flagging="never"
)

# ==========================================
# Launch App
# ==========================================

if __name__ == "__main__":
    demo.launch()