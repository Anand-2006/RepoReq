from __future__ import annotations

import ast
import os
from dataclasses import dataclass, asdict
from typing import Any

from utils import iter_source_files, safe_read_text


@dataclass
class PythonFileAnalysis:
    path: str
    imports: list[str]
    functions: list[str]
    classes: list[str]
    methods: list[str]
    lines: int
    loc: int


def parse_python_file(file_path: str) -> PythonFileAnalysis | None:
    src = safe_read_text(file_path)
    if not src:
        return None

    try:
        tree = ast.parse(src)
    except Exception:
        return None

    imports: list[str] = []
    functions: list[str] = []
    classes: list[str] = []
    methods: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for n in node.names:
                if n.name:
                    imports.append(n.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.append(node.module)
        elif isinstance(node, ast.FunctionDef):
            functions.append(node.name)
        elif isinstance(node, ast.ClassDef):
            classes.append(node.name)
            for child in node.body:
                if isinstance(child, ast.FunctionDef):
                    methods.append(f"{node.name}.{child.name}")

    lines = src.count("\n") + 1
    loc = sum(1 for line in src.splitlines() if line.strip() and not line.strip().startswith("#"))

    return PythonFileAnalysis(
        path=file_path,
        imports=sorted(set(imports)),
        functions=sorted(set(functions)),
        classes=sorted(set(classes)),
        methods=sorted(set(methods)),
        lines=lines,
        loc=loc,
    )


def parse_repo(repo_path: str) -> dict[str, dict[str, Any]]:
    analyses: dict[str, dict[str, Any]] = {}

    for file_path in iter_source_files(repo_path, extensions=(".py",)):
        result = parse_python_file(file_path)
        if result is not None:
            analyses[file_path] = asdict(result)

    return analyses