"""
Category: 02_nlp_transformers
File: extractive_qa_roberta.py
Description: Extractive Question Answering demo using deepset/roberta-base-squad2.
Handles unanswerable questions by checking the [CLS] start logit index (start == 0).
"""

import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering


model_id = "deepset/roberta-base-squad2"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForQuestionAnswering.from_pretrained(model_id)
model.eval()


def answer_question(context: str, question: str) -> str:
    inputs = tokenizer(
        question,
        context,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    )

    with torch.no_grad():
        outputs = model(**inputs)

    start = torch.argmax(outputs.start_logits, dim=-1).item()
    end = torch.argmax(outputs.end_logits, dim=-1).item()

    # SQuAD 2.0 maps unanswerable questions to index 0 (CLS token)
    if start == 0 or end < start:
        return "Unknown"

    answer_ids = inputs["input_ids"][0][start : end + 1]
    return tokenizer.decode(answer_ids, skip_special_tokens=True).strip()


if __name__ == "__main__":
    sample_context = (
        "The Transformer architecture was introduced in the 2017 paper "
        "'Attention Is All You Need' by researchers at Google. "
        "Unlike recurrent neural networks, Transformers process tokens in parallel "
        "using self-attention mechanisms, which significantly accelerates training "
        "on modern GPUs and improves modeling of long-range dependencies."
    )

    print("Q1: When was the Transformer architecture introduced?")
    print("A1:", answer_question(sample_context, "When was the Transformer architecture introduced?"))

    print("\nQ2: How much did the training cost?")
    print("A2:", answer_question(sample_context, "How much did the training cost?"))

    # Optional Gradio web interface (install gradio first: pip install gradio)
    # import gradio as gr
    # gr.Interface(
    #     fn=answer_question,
    #     inputs=[gr.Textbox(label="Context"), gr.Textbox(label="Question")],
    #     outputs=gr.Textbox(label="Answer"),
    # ).launch()
