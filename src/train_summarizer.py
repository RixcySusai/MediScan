import pandas as pd
from datasets import Dataset
from transformers import BartForConditionalGeneration, BartTokenizer, Trainer, TrainingArguments, DataCollatorForSeq2Seq
import torch

# Load the dataset
train_path = "data/splits/train.csv"
test_path = "data/splits/test.csv"

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

# ✅ Use only 50% of the dataset for faster training
train_df = train_df.sample(frac=0.5, random_state=42)
test_df = test_df.sample(frac=0.5, random_state=42)
print(f"🧩 Training on {len(train_df)} samples, Testing on {len(test_df)} samples")

# Prepare datasets hugging dataset format
train_dataset = Dataset.from_pandas(train_df[['report_text']].rename(columns={'report_text': 'text'}))
test_dataset = Dataset.from_pandas(test_df[['report_text']].rename(columns={'report_text': 'text'}))

model_name = "sshleifer/distilbart-cnn-6-6"
tokenizer = BartTokenizer.from_pretrained(model_name)
model = BartForConditionalGeneration.from_pretrained(model_name)

def preprocess(batch):
    inputs = tokenizer(batch['text'], max_length=512, truncation=True, padding="max_length")
    inputs['labels'] = inputs['input_ids'].copy()
    return inputs

print("🔄 Tokenizing dataset...")
train_dataset = train_dataset.map(preprocess, batched=True)
test_dataset = test_dataset.map(preprocess, batched=True)

data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

training_args = TrainingArguments(
    output_dir="models/summarizer",
    eval_strategy="epoch",
    save_strategy="epoch",
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    num_train_epochs=1,  # keep 1 epoch for now
    logging_dir="./logs",
    logging_steps=50,
    save_total_limit=1,
    fp16=torch.cuda.is_available(),
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

print("🚀 Starting fine-tuning (50% data)...")
trainer.train()
trainer.save_model("models/summarizer")
tokenizer.save_pretrained("models/summarizer")
print("✅ Fine-tuning complete! Model saved to models/summarizer")
import sys
sys.exit(0)