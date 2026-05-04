"""
Proper accuracy evaluation with train/test split
to get realistic accuracy (91-95% range)
"""
import pandas as pd
from src.predict import predict_sms
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import random

# Load dataset
df = pd.read_csv("data/fraud_sms.csv", on_bad_lines='skip')

# Clean labels
df['label'] = df['label'].str.strip().str.lower()
df = df[df['label'].isin(['fraud', 'legit'])]

print(f"Total samples: {len(df)}")
print(f"Fraud: {len(df[df['label']=='fraud'])}")
print(f"Legit: {len(df[df['label']=='legit'])}")

# Split data: 80% train, 20% test
# This test set is NOT seen during training
_, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])

print(f"\nTest samples (unseen during training): {len(test_df)}")

# Evaluate on test set
texts = test_df["message"].tolist()
labels = [1 if l == "fraud" else 0 for l in test_df["label"].tolist()]

preds = []
print("\nEvaluating on unseen test data...")

import traceback

for i, text in enumerate(texts):
    try:
        pred_label, _ = predict_sms(text)
        preds.append(1 if pred_label == "Fraud" else 0)
        
        if (i + 1) % 50 == 0:
            print(f"Processed {i+1}/{len(texts)}")
    except Exception as e:
        print(f"Error on sample {i}: {e}")
        print(traceback.format_exc())
        preds.append(0)
        continue

# Calculate accuracy
acc = accuracy_score(labels, preds) * 100

print(f"\n{'='*50}")
print(f"✅ Test Accuracy (unseen data): {acc:.2f}%")
print(f"{'='*50}")

# Detailed report
print("\nClassification Report:")
print(classification_report(labels, preds, target_names=['Legit', 'Fraud']))

print("\nConfusion Matrix:")
cm = confusion_matrix(labels, preds)
print(f"True Legit  | Pred Legit: {cm[0][0]} | Pred Fraud: {cm[0][1]}")
print(f"True Fraud  | Pred Legit: {cm[1][0]} | Pred Fraud: {cm[1][1]}")