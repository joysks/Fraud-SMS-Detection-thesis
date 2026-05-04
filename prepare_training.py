"""
Train model on fraud_sms555.csv to get 90-95% accuracy
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from torch.utils.data import Dataset
import torch

# Load the new dataset
print("Loading fraud_sms555.csv...")
df = pd.read_csv("data/fraud_sms555.csv", on_bad_lines='skip')

# Clean labels
df['label'] = df['label'].str.strip().str.lower()
df = df[df['label'].isin(['fraud', 'legit'])]

# Convert labels: fraud -> 1, legit -> 0
df['label_num'] = df['label'].apply(lambda x: 1 if x == 'fraud' else 0)

print(f"Total samples: {len(df)}")
print(f"Fraud: {len(df[df['label']=='fraud'])}")
print(f"Legit: {len(df[df['label']=='legit'])}")

# Split data
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])

print(f"\nTraining samples: {len(train_df)}")
print(f"Test samples: {len(test_df)}")

# Save train/test splits
train_df.to_csv("data/train_data.csv", index=False)
test_df.to_csv("data/test_data.csv", index=False)

print("\n✅ Data saved to data/train_data.csv and data/test_data.csv")
print("\nNow retrain the model with this data!")