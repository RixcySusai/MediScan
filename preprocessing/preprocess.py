import os
import pandas as pd
from bs4 import BeautifulSoup

# Define paths
input_folder = "data/reports"
output_file = "data/processed/medical_reports.csv"

# Make sure output folder exists
os.makedirs(os.path.dirname(output_file), exist_ok=True)

reports = []

for file_name in os.listdir(input_folder):
    if file_name.endswith(".xml") or file_name.endswith(".html"):
        file_path = os.path.join(input_folder, file_name)
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        soup = BeautifulSoup(content, "html.parser")

        # Extract report sections (FINDINGS + IMPRESSION)
        findings = soup.find("abstracttext", {"label": "FINDINGS"})
        impression = soup.find("abstracttext", {"label": "IMPRESSION"})

        findings_text = findings.get_text(strip=True) if findings else ""
        impression_text = impression.get_text(strip=True) if impression else ""

        if findings_text or impression_text:
            reports.append({
                "file": file_name,
                "findings": findings_text,
                "impression": impression_text
            })

# Save extracted reports
if reports:
    df = pd.DataFrame(reports)
    df.to_csv(output_file, index=False)
    print(f"✅ Extracted {len(df)} reports into {output_file}")
else:
    print("⚠️ No valid reports found in XML files.")
