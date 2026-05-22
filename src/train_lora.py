from __future__ import annotations

import argparse
import os

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)

HAS_CUDA = torch.cuda.is_available()


def format_example(example):
    text = f"""### Instruction:
{example["instruction"]}

### Input:
{example["input"]}

### Response:
{example["output"]}"""
    return {"text": text}


def tokenize_fn(tokenizer, max_length):
    pad_id = tokenizer.pad_token_id

    def inner(example):
        tokens = tokenizer(
            example["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )
        labels = [
            -100 if token_id == pad_id else token_id
            for token_id in tokens["input_ids"]
        ]
        tokens["labels"] = labels
        return tokens

    return inner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/dataset.jsonl")
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--output_dir", default="models/repo_lora")
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()

    if not HAS_CUDA:
        print("=" * 60)
        print("WARNING: No GPU detected.")
        print("Training a 0.5B model on CPU is slow (~10-30 min for")
        print("a tiny dataset). For anything larger, use a GPU.")
        print("=" * 60)

    os.makedirs(args.output_dir, exist_ok=True)

    dataset = load_dataset("json", data_files=args.dataset, split="train")
    dataset = dataset.map(format_example)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name, trust_remote_code=True, use_fast=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    if HAS_CUDA:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            device_map="auto",
            quantization_config=bnb_config,
            trust_remote_code=True,
        )
        model = prepare_model_for_kbit_training(model)
    else:
        # CPU: load in float32, no quantization (bitsandbytes needs CUDA)
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            device_map="cpu",
            torch_dtype=torch.float32,
            trust_remote_code=True,
        )

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    model.config.use_cache = False

    tokenized = dataset.map(tokenize_fn(tokenizer, args.max_length))
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        logging_steps=1,
        save_strategy="epoch",
        save_total_limit=1,
        fp16=False,
        bf16=False,
        use_cpu=not HAS_CUDA,
        remove_unused_columns=False,
        report_to="none",
        dataloader_pin_memory=HAS_CUDA,
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        data_collator=data_collator,
    )

    trainer.train()

    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved to {args.output_dir}")


if __name__ == "__main__":
    main()