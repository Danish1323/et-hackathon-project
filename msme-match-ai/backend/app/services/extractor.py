import os
import json
import pdfplumber
import pandas as pd
from typing import Tuple
from app.models.schemas import BorrowerProfile

def extract_text(file_path: str, filename: str) -> str:
    text = ""
    try:
        if filename.lower().endswith(".pdf"):
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    extracted = page.extract_text()
                    if extracted:
                        text += extracted + "\n"
        elif filename.lower().endswith(".csv"):
            df = pd.read_csv(file_path)
            text = df.to_string()
        else:
            raise ValueError("Unsupported file type")
    except Exception as e:
        raise ValueError(f"Failed to parse file: {str(e)}")
    return text[:10000]

def extract_profile_from_text(text: str, client) -> BorrowerProfile:
    prompt = f"""
Analyze this financial bank statement data and extract the following:
- Estimated monthly income (a single number)
- Income consistency ("high", "medium", or "low")
- Seasonality patterns ("yes" or "no")
- Any risk signals (an array of strings, e.g. ["low balance", "irregular deposits"])

Return ONLY a valid JSON object strictly matching this schema with no markdown:
{{
  "monthly_income": 0,
  "income_stability": "high",
  "seasonality": "yes",
  "risk_flags": []
}}

Text:
{text}
"""
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": prompt}]
    )
    t = response.choices[0].message.content.replace("```json", "").replace("```", "").strip()
    profile_data = json.loads(t)
    return BorrowerProfile(**profile_data)
