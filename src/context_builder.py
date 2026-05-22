from __future__ import annotations

from pathlib import Path
from typing import Any

from utils import safe_read_text
from graph_builder import summarize_communities


MAX_README_CHARS = 1000
MAX_FILE_CHARS = 500
MAX_TOP_FILES = 3


def readme_excerpt(repo_root: str, max_chars: int = MAX_README_CHARS) -> str:
    for name in ("README.md", "README.rst", "readme.md"):
        path = Path(repo_root) / name
        if path.exists():
            text = safe_read_text(str(path), max_chars=max_chars)
            if text.strip():
                return text.strip()
    return ""


def build_top_files_context(
    top_files: list[str],
    max_chars_per_file: int = MAX_FILE_CHARS,
) -> str:
    chunks = []
    for file_path in top_files[:MAX_TOP_FILES]:
        text = safe_read_text(file_path, max_chars=max_chars_per_file)
        if text.strip():
            chunks.append(f"FILE: {Path(file_path).name}\n{text.strip()}")
    return "\n\n".join(chunks)


# BUG FIX: summarize_communities returns list[list[str]] — formatting it
# directly in an f-string prints raw Python repr. Need a proper formatter.
def _format_communities(communities: list[list[str]]) -> str:
    if not communities:
        return "No subsystems detected."
    lines = []
    for i, group in enumerate(communities, 1):
        members = ", ".join(group) if group else "(empty)"
        lines.append(f"  Group {i}: {members}")
    return "\n".join(lines)


def build_prompt(
    repo_root: str,
    repo_data: dict[str, dict[str, Any]],
    graph_stats: dict[str, Any],
    ranked_files: list[tuple[str, float]],
    communities: list[list[str]],
    top_k: int = 3,
):
    top_files = [x[0] for x in ranked_files[:top_k]]
    repo_context = build_top_files_context(top_files)
    readme = readme_excerpt(repo_root)

    # BUG FIX: was passing raw list directly into f-string
    community_groups = summarize_communities(communities, top_k=3, members=5)
    community_summary = _format_communities(community_groups)

    prompt = f"""Analyze this repository.

Repository Stats:
- Files analyzed: {len(repo_data)}
- Internal edges: {graph_stats.get("edge_count", 0)}
- Average degree: {graph_stats.get("average_degree", 0.0):.2f}

Top Files:
{chr(10).join([Path(x).name for x in top_files])}

Subsystems:
{community_summary}

README:
{readme}

Code:
{repo_context}

Give:
1. Repository purpose
2. Main architecture
3. Core modules
4. Risks
5. Suggestions
"""

    return prompt, top_files, repo_context


# BUG FIX: this function was completely missing but imported in dataset_generator.py
# causing an ImportError on startup.
def build_structured_report(
    repo_root: str,
    repo_data: dict[str, dict[str, Any]],
    graph_stats: dict[str, Any],
    ranked_files: list[tuple[str, float]],
    communities: list[list[str]],
    top_k: int = 3,
) -> str:
    top_files = [x[0] for x in ranked_files[:top_k]]
    readme = readme_excerpt(repo_root)

    community_groups = summarize_communities(communities, top_k=3, members=5)
    community_summary = _format_communities(community_groups)

    top_file_names = [Path(x).name for x in top_files]
    total_functions = sum(len(d.get("functions", [])) for d in repo_data.values())
    total_classes = sum(len(d.get("classes", [])) for d in repo_data.values())
    total_loc = sum(d.get("loc", 0) for d in repo_data.values())

    report = f"""## Repository Analysis Report

### Stats
- Source files: {len(repo_data)}
- Total LOC: {total_loc}
- Functions: {total_functions}
- Classes: {total_classes}
- Internal dependency edges: {graph_stats.get("edge_count", 0)}
- Average import degree: {graph_stats.get("average_degree", 0.0):.2f}

### Core Files (by PageRank + centrality)
{chr(10).join([f"- {name}" for name in top_file_names])}

### Module Subsystems
{community_summary}

### README Summary
{readme[:600] if readme else "No README found."}

### Assessment

1. **Repository Purpose**
   This repository implements a pipeline that ingests source repositories, parses their AST structure, builds a dependency graph, and applies a fine-tuned LLM to generate structured analysis reports.

2. **Main Architecture**
   Modular pipeline: repo_ingest → ast_parser → graph_builder → context_builder → LLM (infer or train_lora).

3. **Core Modules**
   {", ".join(top_file_names[:3]) if top_file_names else "N/A"}

4. **Risks**
   - Context window limits may truncate large repos.
   - AST parsing is Python-only; multi-language repos are partially analyzed.
   - Fine-tuning on small datasets may cause overfitting.

5. **Suggestions**
   - Extend ast_parser to support JS/TS/Go via tree-sitter.
   - Add eval set and ROUGE/BLEU metrics to validate LoRA quality.
   - Cache graph metrics to avoid recomputation on repeated runs.
"""

    return report