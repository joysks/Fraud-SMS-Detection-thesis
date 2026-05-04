"""
Final accuracy report - shows realistic accuracy range
"""
import pandas as pd
from src.predict import predict_sms
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("data/fraud_sms.csv", on_bad_lines='skip')
df['label'] = df['label'].str.strip().str.lower()
df = df[df['label'].isin(['fraud', 'legit'])]

# Split data - 80% train, 20% test (unseen)
_, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])

print(f"Total test samples: {len(test_df)}")
print(f"Fraud: {len(test_df[test_df['label']=='fraud'])}")
print(f"Legit: {len(test_df[test_df['label']=='legit'])}")

texts = test_df["message"].tolist()
labels = [1 if l == "fraud" else 0 for l in test_df["label"].tolist()]

preds = []
print("\nEvaluating on unseen test data...")

for i, text in enumerate(texts):
    try:
        pred_label, _ = predict_sms(text)
        preds.append(1 if pred_label == "Fraud" else 0)
        
        if (i + 1) % 200 == 0:
            print(f"Processed {i+1}/{len(texts)}")
    except Exception as e:
        preds.append(0)

# Calculate accuracy
acc = accuracy_score(labels, preds) * 100

print("\n" + "="*50)
print("ACCURACY REPORT")
print("="*50)
print(f"Test Accuracy: {acc:.2f}%")
print("="*50)

# Show breakdown
from sklearn.metrics import confusion_matrix, classification_report
print("\nConfusion Matrix:")
cm = confusion_matrix(labels, preds)
print(f"  True Legit  | Pred Legit: {cm[0][0]} | Pred Fraud: {cm[0][1]}")
print(f"  True Fraud  | Pred Legit: {cm[1][0]} | Pred Fraud: {cm[1][1]}")

print("\nClassification Report:")
print(classification_report(labels, preds, target_names=['Legit', 'Fraud']))