from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
import torch
import uvicorn
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import os
import sys

# Ensure src is in the python path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(BASE_DIR, "src"))

from repo_ingest import ensure_local_repo
from ast_parser import parse_repo
from graph_builder import build_dependency_graph, compute_graph_metrics, rank_files
from context_builder import build_prompt

app = FastAPI()

# Mount the static files for the frontend
ui_dir = os.path.join(BASE_DIR, "ui")
app.mount("/ui", StaticFiles(directory=ui_dir, html=True), name="ui")

# Global vars for ML model
model = None
tokenizer = None
HAS_CUDA = torch.cuda.is_available()
device = "cuda" if HAS_CUDA else "cpu"

# Load the model at startup
@app.on_event("startup")
def load_model():
    global model, tokenizer
    print("Loading model...")
    model_name = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
    adapter_path = os.path.join(BASE_DIR, "models", "repo_lora")
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=True, use_fast=True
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
            model_name,
            device_map="auto",
            quantization_config=bnb_config,
            trust_remote_code=True,
        )
    else:
        base = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="cpu",
            dtype=torch.float32,
            trust_remote_code=True,
        )
    
    # Check if adapter path exists
    if os.path.exists(adapter_path):
        model = PeftModel.from_pretrained(base, adapter_path)
    else:
        print("Warning: adapter_path not found, using base model.")
        model = base
        
    model.eval()
    print("Model loaded successfully.")

@app.post("/api/analyze")
async def analyze_repo(request: Request):
    data = await request.json()
    repo_url = data.get("url")
    if not repo_url:
        return JSONResponse({"error": "No url provided"}, status_code=400)
    
    try:
        data_dir = os.path.join(BASE_DIR, "data", "raw_repos")
        repo_root = ensure_local_repo(repo_url, base_dir=data_dir)
        repo_data = parse_repo(repo_root)
        G = build_dependency_graph(repo_root, repo_data)
        metrics = compute_graph_metrics(G)
        ranked = rank_files(G, repo_data, metrics.get("pagerank"), metrics.get("centrality"))
        graph_stats = {
            "edge_count": G.number_of_edges(),
            "average_degree": metrics.get("average_degree", 0),
        }
        
        prompt, top_files, repo_context = build_prompt(
            repo_root=repo_root,
            repo_data=repo_data,
            graph_stats=graph_stats,
            ranked_files=ranked,
            communities=metrics.get("communities", []),
            top_k=6,
        )

        # Generate response using the local model
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(device)

        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=300,
                do_sample=True,
                temperature=0.3,
                top_p=0.9,
                repetition_penalty=1.1,
                pad_token_id=tokenizer.eos_token_id,
            )
        prompt_len = inputs["input_ids"].shape[1]
        generated = output[0][prompt_len:]
        text = tokenizer.decode(generated, skip_special_tokens=True)

        # Format Graph nodes and edges
        nodes = []
        edges = []
        node_map = {}
        for i, (f, score) in enumerate(ranked[:20]):
            node_map[f] = i + 1
            filename = f.split('/')[-1]
            # Determine color by some simple metric
            color = '#3b82f6' if i > 5 else '#ef4444' # top 5 are hotspots
            nodes.append({
                "id": i + 1,
                "label": filename,
                "title": f"File: {f} | Score: {score:.2f}",
                "value": (metrics.get("pagerank", {}).get(f, 0.1) * 100) + 15,
                "color": color,
                "font": {"color": "#ffffff"}
            })
        
        for u, v in G.edges():
            if u in node_map and v in node_map:
                edges.append({"from": node_map[u], "to": node_map[v]})

        # Insights
        insights = [
            {
                "type": "info",
                "title": "Local Model Analysis",
                "desc": "The model has analyzed the top-ranked files and architecture.",
                "code": "",
                "fix": text
            }
        ]
        
        # We can extract potential Python faults based on some rules or just rely on the LLM output.
        # But for the UI, we parse the text a bit or just show it raw.
        
        # Stats
        import getpass
        stats = [
            {"label": "Owner", "value": repo_url.split("/")[-2] if len(repo_url.split("/")) > 2 else "Unknown"},
            {"label": "Primary Language", "value": "Python"},
            {"label": "Analyzed Files", "value": len(repo_data)},
            {"label": "Dependencies", "value": G.number_of_edges()}
        ]

        return {
            "stats": stats,
            "insights": insights,
            "graph": {
                "nodes": nodes,
                "edges": edges
            }
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse({"error": str(e)}, status_code=500)

@app.post("/api/chat")
async def chat(request: Request):
    data = await request.json()
    message = data.get("message")
    
    # We create a simple prompt to have the assistant answer
    prompt = f"User asks about the repository: {message}\nAssistant:"
    
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=True,
            temperature=0.7,
            pad_token_id=tokenizer.eos_token_id,
        )
    prompt_len = inputs["input_ids"].shape[1]
    generated = output[0][prompt_len:]
    text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    
    if not text:
        text = "I'm sorry, I couldn't generate a response."

    return {"reply": text}

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
