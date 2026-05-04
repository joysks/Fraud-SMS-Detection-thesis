"""
Fresh accuracy test on combined_sms.csv (new dataset)
- F1-score calculation
- Duplicate check
- Leakage check
"""
import pandas as pd
from src.predict import predict_sms
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
import hashlib

# Load the combined dataset (new data for testing)
print("Loading combined_sms.csv...")
df = pd.read_csv("data/combined_sms.csv", on_bad_lines='skip')

# Clean labels
df['label'] = df['label'].str.strip().str.lower()
df = df[df['label'].isin(['fraud', 'legit'])]

print(f"Total samples in combined_sms.csv: {len(df)}")
print(f"Fraud: {len(df[df['label']=='fraud'])}")
print(f"Legit: {len(df[df['label']=='legit'])}")

# ============================================
# 1. DUPLICATE CHECK
# ============================================
print("\n" + "="*50)
print("1. DUPLICATE CHECK")
print("="*50)

# Check for duplicate messages
duplicates = df[df.duplicated(subset=['message'], keep=False)]
print(f"Duplicate messages found: {len(duplicates)}")

if len(duplicates) > 0:
    print("\nSample duplicates:")
    dup_samples = duplicates['message'].value_counts().head(5)
    for msg, count in dup_samples.items():
        print(f"  - '{msg[:50]}...' appears {count} times")

# ============================================
# 2. LEAKAGE CHECK (vs training data)
# ============================================
print("\n" + "="*50)
print("2. LEAKAGE CHECK")
print("="*50)

# Load training data
train_df = pd.read_csv("data/fraud_sms.csv", on_bad_lines='skip')
train_df['label'] = train_df['label'].str.strip().str.lower()

# Check overlap
train_messages = set(train_df['message'].str.lower().str.strip())
test_messages = set(df['message'].str.lower().str.strip())

overlap = train_messages.intersection(test_messages)
print(f"Messages in training data: {len(train_messages)}")
print(f"Messages in test data: {len(test_messages)}")
print(f"Overlapping messages (potential leakage): {len(overlap)}")

if len(overlap) > 0:
    print(f"\n⚠️ Warning: {len(overlap)} messages appear in both datasets!")
    print("These will be excluded from final test")

# Remove overlapping messages (leakage)
df_clean = df[~df['message'].str.lower().str.strip().isin(overlap)]
print(f"\nClean test samples (no leakage): {len(df_clean)}")

# ============================================
# 3. FRESH TEST ON CLEAN DATA
# ============================================
print("\n" + "="*50)
print("3. FRESH ACCURACY TEST")
print("="*50)

# Use a sample for testing (faster)
sample_size = min(200, len(df_clean))
df_test = df_clean.sample(n=sample_size, random_state=42)

texts = df_test["message"].tolist()
labels = [1 if l == "fraud" else 0 for l in df_test["label"].tolist()]

preds = []
print(f"\nTesting {sample_size} clean samples...")

for i, text in enumerate(texts):
    try:
        pred_label, _ = predict_sms(text)
        preds.append(1 if pred_label == "Fraud" else 0)
        
        if (i + 1) % 50 == 0:
            print(f"Processed {i+1}/{sample_size}")
    except Exception as e:
        print(f"Error on sample {i}: {e}")
        preds.append(0)

# ============================================
# 4. CALCULATE METRICS
# ============================================
print("\n" + "="*50)
print("4. METRICS RESULTS")
print("="*50)

accuracy = accuracy_score(labels, preds) * 100
precision = precision_score(labels, preds) * 100
recall = recall_score(labels, preds) * 100
f1 = f1_score(labels, preds) * 100

print(f"\n📊 PERFORMANCE METRICS:")
print(f"   Accuracy:  {accuracy:.2f}%")
print(f"   Precision: {precision:.2f}%")
print(f"   Recall:    {recall:.2f}%")
print(f"   F1-Score:  {f1:.2f}%")

print("\n" + "="*50)
print("SUMMARY")
print("="*50)
print(f"Dataset: combined_sms.csv (fresh data)")
print(f"Clean test samples: {sample_size}")
print(f"Duplicates found: {len(duplicates)}")
print(f"Leakage (overlap): {len(overlap)}")
print(f"Final F1-Score: {f1:.2f}%")