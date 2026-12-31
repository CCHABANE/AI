"""
Category: 04_llm_finetuning
File: qwen2_5_qlora_t4.py
Description: Minimal 4-bit QLoRA fine-tuning pipeline demo for
Qwen/Qwen2.5-0.5B-Instruct configured for Google Colab T4 GPU compatibility
(fp16=False, bf16=False, paged_adamw_8bit).

Note: Uses 3 ChatML examples solely to verify the QLoRA training and inference
pipeline end-to-end (smoke test). Expand the dataset and separate train/test
prompts before evaluating generalization.
"""

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


# 1. Sample ChatML instruction-output pairs
train_data = [
    {
        "messages": [
            {
                "role": "user",
                "content": "How does the printer convert the reflected light into digital data?",
            },
            {
                "role": "assistant",
                "content": (
                    "The LED light reflects off the paper into the scanner, which converts it "
                    "into an analog electric signal. Then, the ADC (Analog-to-Digital Converter) "
                    "converts this analog signal into a digital signal (0s and 1s) for the processor."
                ),
            },
        ]
    },
    {
        "messages": [
            {
                "role": "user",
                "content": "What is the role of DAC (Digital-to-Analog Converter) in a printer?",
            },
            {
                "role": "assistant",
                "content": (
                    "The DAC converts the digital commands from the processor into higher-energy "
                    "analog electrical signals that power the mechanical components, such as the "
                    "printer head and motor."
                ),
            },
        ]
    },
    {
        "messages": [
            {
                "role": "user",
                "content": "Give another example of a device that uses Analog-to-Digital conversion.",
            },
            {
                "role": "assistant",
                "content": (
                    "An alarm system detects human body heat as an analog signal using a sensor, "
                    "converts it to a digital signal for processing, and triggers the alarm if "
                    "the threshold is exceeded."
                ),
            },
        ]
    },
]

dataset = Dataset.from_list(train_data)
print("Dataset size:", len(dataset))

# 2. Load base model in 4-bit NF4 quantization (QLoRA)
model_id = "Qwen/Qwen2.5-0.5B-Instruct"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    quantization_config=bnb_config,
    device_map="auto",
)

# 3. Prepare model for k-bit training and attach LoRA adapters
model = prepare_model_for_kbit_training(model)

peft_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

# 4. Configure SFTTrainer with bf16/fp16 disabled to avoid T4 GEMM issues
training_args = SFTConfig(
    output_dir="./qwen_lora_results",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    num_train_epochs=3,
    logging_steps=1,
    save_strategy="no",
    fp16=False,
    bf16=False,
    optim="paged_adamw_8bit",
)

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    args=training_args,
)

print("Training started...")
trainer.train()

# Optional: save trained LoRA adapter weights
# model.save_pretrained("./qwen_printer_lora")
# tokenizer.save_pretrained("./qwen_printer_lora")

# 5. Quick inference check on the fine-tuned adapter
test_messages = [
    {
        "role": "user",
        "content": "What is the role of DAC (Digital-to-Analog Converter) in a printer?",
    }
]

prompt = tokenizer.apply_chat_template(
    test_messages,
    tokenize=False,
    add_generation_prompt=True,
)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=100)

response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1] :], skip_special_tokens=True)
print("\nAfter fine-tuning:")
print(response)
