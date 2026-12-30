# AI & Deep Learning Cookbook

A structured collection of hands-on machine learning, deep learning, NLP, multimodal, and LLM fine-tuning implementations.  
This repository serves as a **practical learning roadmap**—progressing from core neural network training loops built from scratch in PyTorch to modern Transformer pipelines and 4-bit QLoRA fine-tuning.

> **Scope Note:** The scripts in this repository are clean, runnable educational demos and proof-of-concept experiments (including T4 GPU smoke tests). They prioritize clarity of architecture and pipeline mechanics over large-scale benchmarking.

---

## Learning Roadmap

- [x] **Phase 1 — Fundamentals (PyTorch from Scratch):** Training loops, MLP function approximation, CNN image classification, and character-level RNNs.
- [x] **Phase 2 — NLP & Transformers:** Extractive QA, automatic question generation, and minimal Retrieval-Augmented Generation (RAG).
- [x] **Phase 3 — Multimodal (Vision-Language):** Image captioning paired with semantic similarity evaluation.
- [x] **Phase 4 — LLM Fine-Tuning:** 4-bit quantized LoRA (QLoRA) training and inference adapted for T4 GPUs.
- [ ] **Phase 5 — Classical Machine Learning *(Planned)*:** Scikit-learn baselines, feature engineering, and proper `train/val/test` evaluation workflows.
- [ ] **Phase 6 — Full End-to-End Evaluation *(Planned)*:** Expanding a QLoRA/RAG pipeline with larger datasets, baseline comparisons, and error analysis.

---

## Repository Structure

```text
ai-ml-cookbook/
├── README.md
├── requirements.txt
├── 01_fundamentals/
│   ├── mlp_function_approximation.py   # Basic MLP training loop (MSELoss & Adam)
│   ├── cnn_cifar10.py                  # Custom CNN on CIFAR-10 with test evaluation
│   └── char_rnn_language_model.py      # Character-level RNN from scratch
├── 02_nlp_transformers/
│   ├── extractive_qa_roberta.py        # Extractive QA (deepset/roberta-base-squad2)
│   ├── question_generation_t5.py       # Question Generation (valhalla/t5-small-qg-hl)
│   └── semantic_retrieval_flan_t5.py   # Mini-RAG (all-MiniLM-L6-v2 + google/flan-t5-base)
├── 03_multimodal/
│   └── blip_caption_similarity.py      # BLIP captioning + MiniLM cosine similarity (Kaggle dataset)
└── 04_llm_finetuning/
    └── qwen2_5_qlora_t4.py             # 4-bit QLoRA pipeline for Qwen2.5-0.5B-Instruct (Colab T4)
