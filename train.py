print("🚀 TRAIN SCRIPT STARTED")

import os
import torch
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from transformers import BertForSequenceClassification, BertTokenizer, Trainer, TrainingArguments, DataCollatorWithPadding
from torch.utils.data import Subset
from dataset import SMSDataset

# device
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# dataset path
csv_path = r"E:\Fraud_SMS_Detection_Project\data\fraud_sms.csv"

# tokenizer + dataset
tokenizer = BertTokenizer.from_pretrained("bert-base-multilingual-cased")
dataset = SMSDataset(csv_path, tokenizer=tokenizer)

print("Dataset size:", len(dataset))

# split
train_idx, test_idx = train_test_split(
    list(range(len(dataset))),
    test_size=0.2,
    random_state=42
)

train_dataset = Subset(dataset, train_idx)
test_dataset = Subset(dataset, test_idx)

print("Train:", len(train_dataset), "Test:", len(test_dataset))

# model
model = BertForSequenceClassification.from_pretrained(
    "bert-base-multilingual-cased",
    num_labels=2
).to(device)

# training args
training_args = TrainingArguments(
    output_dir="./models/saved_model",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    logging_steps=50,
    report_to="none"
)

# accuracy
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {"accuracy": accuracy_score(labels, preds)}

# trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    tokenizer=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics
)

print("🔥 Training started...")
trainer.train()

# evaluate
result = trainer.evaluate()
print("🎯 Accuracy:", result["eval_accuracy"])

# save
trainer.save_model("./models/saved_model/final")
tokenizer.save_pretrained("./models/saved_model/final")

print("💾 Model saved successfully!")