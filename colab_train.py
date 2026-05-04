# 🎯 Fraud SMS Detection - Google Colab Training
# এই code টা Google Colab এ run করবেন

# Step 1: Google Colab open করুন
# https://colab.research.google.com

# Step 2: নিচের code copy করে paste করুন:

# ========================
# 📦 Install & Import
# ========================
!pip install transformers torch pandas scikit-learn

import pandas as pd
import torch
from sklearn.metrics import accuracy_score
from transformers import (
    BertForSequenceClassification, 
    BertTokenizer, 
    Trainer, 
    TrainingArguments, 
    DataCollatorWithPadding
)
from torch.utils.data import Dataset
import os

# ========================
# 📂 Upload Data
# ========================
# আপনার data Google Drive থেকে mount করুন
from google.colab import drive
drive.mount('/content/drive')

# ========================
# 📊 Dataset Class
# ========================
class SMSDataset(Dataset):
    def __init__(self, csv_path, tokenizer, max_length=128):
        df = pd.read_csv(csv_path, on_bad_lines='skip')
        self.texts = df["message"].tolist()
        self.labels = [1 if l.strip().lower() == "fraud" else 0 for l in df["label"]]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long)
        }

# ========================
# 🚀 Training Function
# ========================
def train_model(csv_path, output_dir="/content/drive/MyDrive/fraud_model"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    model_name = "bert-base-multilingual-cased"
    tokenizer = BertTokenizer.from_pretrained(model_name)
    model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)
    
    dataset = SMSDataset(csv_path, tokenizer=tokenizer)
    print(f"✅ Loaded {len(dataset)} samples")
    
    # Split data
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])
    
    # Training args - optimized for speed
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        warmup_ratio=0.1,
        weight_decay=0.01,
        learning_rate=2e-5,
        logging_steps=50,
        save_strategy="epoch",
        evaluation_strategy="epoch",
        load_best_model_at_end=True,
        report_to="none"
    )
    
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = torch.argmax(torch.tensor(logits), dim=1)
        acc = accuracy_score(labels, predictions)
        return {"accuracy": acc}
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )
    
    print("🚀 Starting training...")
    trainer.train()
    
    results = trainer.evaluate()
    print(f"✅ Final Accuracy: {results['eval_accuracy']*100:.2f}%")
    
    # Save model
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"💾 Model saved to: {output_dir}")

# ========================
# ▶️ RUN THIS
# ========================
# আপনার data file এর path দিন:
csv_path = "/content/drive/MyDrive/fraud_sms.csv"  # আপনার file এর path

# Train শুরু করুন:
train_model(csv_path)

print("\n🎉 Training Complete!")
print("📥 Model ডাউনলোড করুন Google Drive থেকে")