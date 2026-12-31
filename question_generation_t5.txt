"""
Category: 02_nlp_transformers
File: question_generation_t5.py
Description: Automatic Question Generation (QG) using valhalla/t5-small-qg-hl
with word-level chunking and Beam Search decoding.
"""

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


model_id = "valhalla/t5-small-qg-hl"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
model.eval()


def generate_questions(chunks: list[str], num_return_sequences: int = 2) -> list[str]:
    prompts = [f"generate question: {chunk}" for chunk in chunks]
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
    )

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=64,
            num_beams=4,
            no_repeat_ngram_size=2,
            num_return_sequences=num_return_sequences,
        )

    return tokenizer.batch_decode(outputs, skip_special_tokens=True)


if __name__ == "__main__":
    text = (
        "Photosynthesis is the process by which green plants convert sunlight, "
        "water, and carbon dioxide into glucose and oxygen. This process takes "
        "place inside chloroplasts, which contain the green pigment chlorophyll."
    )

    words = text.split()
    chunk_size = 20
    chunks = [" ".join(words[i : i + chunk_size]) for i in range(0, len(words), chunk_size)]

    all_questions = generate_questions(chunks, num_return_sequences=2)
    for i, question in enumerate(all_questions, start=1):
        print(f"Question {i}: {question}")
