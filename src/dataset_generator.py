from __future__ import annotations

import argparse
import os
from pathlib import Path

from repo_ingest import ensure_local_repo
from ast_parser import parse_repo
from graph_builder import build_dependency_graph, compute_graph_metrics, rank_files
from context_builder import build_prompt, build_structured_report
from utils import append_jsonl, write_jsonl, read_lines


def generate_example(repo_input: str, base_dir: str = "data/raw_repos") -> dict:
    repo_root = ensure_local_repo(repo_input, base_dir=base_dir)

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

    output = build_structured_report(
        repo_root=repo_root,
        repo_data=repo_data,
        graph_stats=graph_stats,
        ranked_files=ranked,
        communities=metrics["communities"],
        top_k=6,
    )

    return {
        "instruction": "Analyze this repository",
        "input": prompt,
        "output": output,
    }


def build_dataset(
    repo_list: list[str],
    out_path: str = "data/dataset.jsonl",
    base_dir: str = "data/raw_repos",
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    records = []

    for repo in repo_list:
        try:
            records.append(generate_example(repo, base_dir=base_dir))
            print(f"ok: {repo}")
        except Exception as e:
            print(f"skip: {repo} -> {e}")

    write_jsonl(records, out_path)
    print(f"saved: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", action="append", default=[])
    parser.add_argument("--repo_file", default="")
    parser.add_argument("--out", default="data/dataset.jsonl")
    parser.add_argument("--base_dir", default="data/raw_repos")
    args = parser.parse_args()

    repos = list(args.repo)

    if args.repo_file:
        repos.extend(read_lines(args.repo_file))

    if not repos:
        raise ValueError("Provide at least one repo via --repo or --repo_file")

    build_dataset(repos, out_path=args.out, base_dir=args.base_dir)


if __name__ == "__main__":
    main()