from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, List, Optional


SOURCE_EXTENSIONS = (".py", ".js", ".ts", ".cpp", ".java", ".go", ".rb", ".rs")
IGNORE_PATTERNS = (
    "/.git/",
    "/__pycache__/",
    "/build/",
    "/dist/",
    "/venv/",
    "/.venv/",
    "/node_modules/",
    "/tests/",
    "/test/",
    "/examples/",
    "/example/",
    "/docs/",
    "/doc/",
    "/tutorial/",
)


def normalize_path(path: str) -> str:
    return Path(path).as_posix()


def is_valid_analysis_path(path: str, ignore_patterns: Iterable[str] = IGNORE_PATTERNS) -> bool:
    p = normalize_path(path).lower()
    return not any(pattern in p for pattern in ignore_patterns)


def iter_source_files(repo_path: str, extensions: tuple[str, ...] = SOURCE_EXTENSIONS) -> List[str]:
    repo_path = os.path.abspath(repo_path)
    result: List[str] = []

    for root, dirs, files in os.walk(repo_path):
        dirs[:] = [d for d in dirs if is_valid_analysis_path(os.path.join(root, d) + "/")]
        for file in files:
            if file.endswith(extensions):
                full = os.path.join(root, file)
                if is_valid_analysis_path(full):
                    result.append(full)

    return result


def safe_read_text(path: str, max_chars: Optional[int] = None) -> str:
    try:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        if max_chars is not None:
            return text[:max_chars]
        return text
    except Exception:
        return ""


def basename_no_ext(path: str) -> str:
    return Path(path).stem


def write_jsonl(records: list[dict], out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def append_jsonl(record: dict, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_lines(path: str) -> list[str]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def file_count_by_ext(files: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for file in files:
        ext = Path(file).suffix.lower()
        counts[ext] = counts.get(ext, 0) + 1
    return counts