from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import networkx as nx

from utils import basename_no_ext, is_valid_analysis_path, normalize_path


IGNORE_FOLDER_PARTS = ("tests", "test", "examples", "example", "docs", "doc", "tutorial")


def _relative_module_candidates(file_path: str, repo_root: str) -> list[str]:
    rel = Path(file_path).resolve().relative_to(Path(repo_root).resolve()).as_posix()
    parts = rel.split("/")
    stem = Path(parts[-1]).stem

    if stem == "__init__":
        parts = parts[:-1]
        if not parts:
            return []

    dotted = ".".join(Path(rel).with_suffix("").parts)
    candidates = [dotted]

    dotted_parts = dotted.split(".")
    for i in range(1, len(dotted_parts)):
        candidates.append(".".join(dotted_parts[i:]))

    candidates.append(stem)
    return sorted(set(candidates), key=len, reverse=True)


def build_dependency_graph(repo_root: str, repo_data: dict[str, dict[str, Any]]) -> nx.DiGraph:
    G = nx.DiGraph()

    file_candidates: dict[str, list[str]] = {}
    candidate_to_file: dict[str, str] = {}

    for file_path in repo_data.keys():
        if not is_valid_analysis_path(file_path):
            continue
        cands = _relative_module_candidates(file_path, repo_root)
        file_candidates[file_path] = cands
        for c in cands:
            if c not in candidate_to_file:
                candidate_to_file[c] = file_path

    for file_path, data in repo_data.items():
        if not is_valid_analysis_path(file_path):
            continue

        G.add_node(file_path)

        for imp in data.get("imports", []):
            imp = imp.strip()
            if not imp:
                continue

            if imp in candidate_to_file:
                target = candidate_to_file[imp]
                if target != file_path:
                    G.add_edge(file_path, target)
                continue

            for cand, target in candidate_to_file.items():
                if imp == cand or imp.startswith(cand + ".") or cand.startswith(imp + "."):
                    if target != file_path:
                        G.add_edge(file_path, target)
                    break

    return G


def compute_graph_metrics(G: nx.DiGraph) -> dict[str, Any]:
    if G.number_of_nodes() == 0:
        return {
            "pagerank": {},
            "centrality": {},
            "communities": [],
            "average_degree": 0.0,
        }

    pagerank = nx.pagerank(G)
    centrality = nx.degree_centrality(G)
    avg_degree = sum(dict(G.degree()).values()) / G.number_of_nodes()

    try:
        from networkx.algorithms.community import greedy_modularity_communities

        communities = [sorted(list(c)) for c in greedy_modularity_communities(G.to_undirected())]
    except Exception:
        communities = []

    return {
        "pagerank": pagerank,
        "centrality": centrality,
        "communities": communities,
        "average_degree": avg_degree,
    }


def rank_files(
    G: nx.DiGraph,
    repo_data: dict[str, dict[str, Any]],
    pagerank: dict[str, float] | None = None,
    centrality: dict[str, float] | None = None,
) -> list[tuple[str, float]]:
    pagerank = pagerank or {}
    centrality = centrality or {}

    ranked: list[tuple[str, float]] = []

    for file_path, data in repo_data.items():
        p = normalize_path(file_path).lower()
        if "/tests/" in p or "/test/" in p:
            continue

        indeg = G.in_degree(file_path)
        outdeg = G.out_degree(file_path)

        utility_penalty = 1.0
        if indeg > 5 and outdeg <= 1:
            utility_penalty = 0.3

        score = (
            pagerank.get(file_path, 0.0) * 10.0
            + centrality.get(file_path, 0.0) * 5.0
            + len(data.get("functions", [])) * 0.1
            + len(data.get("imports", [])) * 0.05
        ) * utility_penalty

        ranked.append((file_path, score))

    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked


def summarize_communities(communities: list[list[str]], top_k: int = 5, members: int = 6) -> list[list[str]]:
    out: list[list[str]] = []
    for comm in communities[:top_k]:
        items = [Path(x).name for x in comm if Path(x).name != "__init__.py"]
        deduped = []
        for item in items:
            if item not in deduped:
                deduped.append(item)
        out.append(deduped[:members])
    return out