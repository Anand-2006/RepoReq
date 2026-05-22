from __future__ import annotations

import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from repo_ingest import ensure_local_repo
from ast_parser import parse_repo
from graph_builder import build_dependency_graph, compute_graph_metrics, rank_files
from context_builder import build_prompt

HAS_CUDA = torch.cuda.is_available()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    parser.add_argument("--adapter_path", default="models/repo_lora")
    parser.add_argument("--max_new_tokens", type=int, default=300)
    args = parser.parse_args()

    repo_root = ensure_local_repo(args.repo)
    repo_data = parse_repo(repo_root)
    G = build_dependency_graph(repo_root, repo_data)
    metrics = compute_graph_metrics(G)
    ranked = rank_files(G, repo_data, metrics["pagerank"], metrics["centrality"])
    graph_stats = {
        "edge_count": G.number_of_edges(),
        "average_degree": metrics["average_degree"],
    }

    prompt, top_files, repo_context = build_prompt(
        repo_root=repo_root,
        repo_data=repo_data,
        graph_stats=graph_stats,
        ranked_files=ranked,
        communities=metrics["communities"],
        top_k=6,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name, trust_remote_code=True, use_fast=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    if HAS_CUDA:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        base = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            device_map="auto",
            quantization_config=bnb_config,
            trust_remote_code=True,
        )
    else:
        base = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            device_map="cpu",
            dtype=torch.float32,
            trust_remote_code=True,
        )

    model = PeftModel.from_pretrained(base, args.adapter_path)
    model.eval()

    device = "cuda" if HAS_CUDA else "cpu"
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    ).to(device)

    print("Generating analysis (this may take a minute on CPU)...")
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=0.3,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
        )

    prompt_len = inputs["input_ids"].shape[1]
    generated = output[0][prompt_len:]
    text = tokenizer.decode(generated, skip_special_tokens=True)
    print(text)


if __name__ == "__main__":
    main()