import pandas as pd
import os
from sklearn.model_selection import train_test_split

# Load the extracted reports
input_file = "data/processed/medical_reports.csv"
output_dir = "data/splits"
os.makedirs(output_dir, exist_ok=True)

# Read the CSV
df = pd.read_csv(input_file)

# Combine 'findings' and 'impression' into a single text
df['report_text'] = df['findings'].fillna('') + ' ' + df['impression'].fillna('')
df['report_text'] = df['report_text'].str.replace(r'\s+', ' ', regex=True).str.strip()

# Remove empty ones
df = df[df['report_text'].str.len() > 20]

# Split into train and test (80/20)
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

# Save them
train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)
test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False)

print(f"✅ Cleaned and split dataset created!")
print(f"   Train size: {len(train_df)}")
print(f"   Test size: {len(test_df)}")
