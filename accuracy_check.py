import pandas as pd
from src.predict import predict_sms
from sklearn.metrics import accuracy_score

# Dataset lode
df = pd.read_csv("data/fraud_sms.csv", on_bad_lines='skip')

# Use a sample for quick accuracy check
sample_size = min(500, len(df))
df = df.sample(n=sample_size, random_state=42)

texts = df["message"].tolist()
labels_text = df["label"].tolist()

# Label mapping: 'fraud' -> 1, 'legit' -> 0
labels = [1 if l.strip().lower() == "fraud" else 0 for l in labels_text]

# Model use  prediction
preds = []
correct = 0
total = len(texts)

print(f"Testing {total} samples...")

for i, text in enumerate(texts):
    try:
        pred_label, _ = predict_sms(text)
        preds.append(1 if pred_label == "Fraud" else 0)
        
        if (i + 1) % 50 == 0:
            print(f"Processed {i+1}/{total}")
    except Exception as e:
        print(f"Error on sample {i}: {e}")
        preds.append(0)  # Default to legit on error

# Accuracy calculation
acc = accuracy_score(labels, preds) * 100
print(f"✅ Test Accuracy: {acc:.2f}%")


#python accuracy_check.py
