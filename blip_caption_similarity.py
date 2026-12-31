"""
Category: 03_multimodal
File: blip_caption_similarity.py
Description: Vision-Language pipeline generating product image captions with
Salesforce/blip-image-captioning-base and scoring them against reference
descriptions using all-MiniLM-L6-v2 and cosine similarity.
Includes quick EDA on the Kaggle mini product dataset.
"""

import os
import kagglehub
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sentence_transformers import SentenceTransformer
from transformers import BlipProcessor, BlipForConditionalGeneration


# 1. Load BLIP captioning model and Sentence-Transformer encoder
blip_id = "Salesforce/blip-image-captioning-base"
processor = BlipProcessor.from_pretrained(blip_id)
image_model = BlipForConditionalGeneration.from_pretrained(blip_id)
image_model.eval()

text_model = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Download dataset from Kaggle and run quick EDA
path = kagglehub.dataset_download("nirmalsankalana/mini-product-image-and-text-dataset")
print("Dataset path:", path)
print("Directory contents:", os.listdir(path))

df = pd.read_csv(os.path.join(path, "data.csv"))
print("\nDataset preview:")
print(df.head())
print("Columns:", list(df.columns))
print("Total rows:", len(df))
print("Unique categories:", df["category"].nunique())
print("Top 10 categories:\n", df["category"].value_counts().head(10))
print("Sample images:", os.listdir(os.path.join(path, "data"))[:10])

# 3. Generate caption for the first product image
image_name = df.iloc[0]["image"]
image_path = os.path.join(path, "data", image_name)
img = Image.open(image_path).convert("RGB")

inputs = processor(img, return_tensors="pt")
with torch.no_grad():
    outputs = image_model.generate(**inputs)

generated_desc = processor.decode(outputs[0], skip_special_tokens=True)
true_desc = df.iloc[0]["description"]

# 4. Measure semantic similarity between generated and reference captions
embeddings = torch.tensor(text_model.encode([generated_desc, true_desc]))
similarity = F.cosine_similarity(embeddings[0], embeddings[1], dim=0).item()

print(f"\nGenerated description: {generated_desc}")
print(f"Reference description: {true_desc}")
print(f"Cosine similarity    : {similarity:.4f}")
