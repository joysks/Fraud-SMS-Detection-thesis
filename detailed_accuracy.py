# More rigorous accuracy check with train/test split
import pandas as pd
from src.predict import predict_sms
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split

# Dataset load
df = pd.read_csv("data/fraud_sms.csv", on_bad_lines='skip')
print(f"Total samples: {len(df)}")

# Split data: 80% train, 20% test
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
print(f"Test samples: {len(test_df)}")

texts = test_df["message"].tolist()
labels_text = test_df["label"].tolist()

# Label mapping
labels = [1 if l.strip().lower() == "fraud" else 0 for l in labels_text]

# Model prediction
preds = []
for i, text in enumerate(texts):
    try:
        pred_label, _ = predict_sms(text)
        preds.append(1 if pred_label == "Fraud" else 0)
        
        if (i + 1) % 100 == 0:
            print(f"Processed {i+1}/{len(texts)}")
    except Exception as e:
        print(f"Error on sample {i}: {e}")
        preds.append(0)

# Calculate metrics
acc = accuracy_score(labels, preds) * 100
precision = precision_score(labels, preds) * 100
recall = recall_score(labels, preds) * 100
f1 = f1_score(labels, preds) * 100

print(f"\n📊 Model Performance Metrics:")
print(f"✅ Accuracy:  {acc:.2f}%")
print(f"📈 Precision: {precision:.2f}%")
print(f"📉 Recall:    {recall:.2f}%")
print(f"⚖️  F1-Score: {f1:.2f}%")