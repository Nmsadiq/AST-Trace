"""Context building utilities for the AI-Code-Summarizer project.

This module implements Phase 3 of the research prototype. It transforms
structured AST metadata into concise natural-language contexts suitable for
Large Language Model based code summarization.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any


logger = logging.getLogger(__name__)


class ContextBuilder:
    """Build natural-language file contexts from extracted AST metadata."""

    def __init__(
        self,
        output_dir: str | Path,
    ) -> None:
        """Initialize the context builder.

        Args:
            output_dir: Repository-specific directory containing pipeline artifacts.
        """
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.ast_data_path = self.output_dir / "ast_data.json"
        self.output_path = self.output_dir / "context.json"

    def build(self) -> dict[str, Any]:
        """Build contexts for every parsed Python file and save them as JSON.

        Returns:
            A dictionary containing repository metadata and generated contexts.

        Raises:
            FileNotFoundError: If the AST data file does not exist.
            json.JSONDecodeError: If the AST data file is invalid JSON.
            OSError: If files cannot be read or written.
            ValueError: If the AST data shape is invalid.
        """
        logger.info("Starting context building from AST data: %s", self.ast_data_path)

        ast_data = self._load_ast_data()
        self._repository_root = Path(str(ast_data.get("repository_path", "."))).expanduser()
        parsed_files = ast_data.get("files")

        if not isinstance(parsed_files, list):
            raise ValueError("AST data must contain a 'files' list.")

        contexts = [
            self._build_file_context(file_data)
            for file_data in parsed_files
            if isinstance(file_data, dict)
        ]

        result = {
            "repository_name": ast_data.get("repository_name"),
            "repository_path": ast_data.get("repository_path"),
            "total_contexts": len(contexts),
            "contexts": contexts,
        }

        self._save_results(result)

        logger.info("Context building completed: %s contexts generated", len(contexts))
        return result

    def _load_ast_data(self) -> dict[str, Any]:
        """Load AST metadata from disk."""
        try:
            with self.ast_data_path.open("r", encoding="utf-8") as file:
                ast_data = json.load(file)
        except FileNotFoundError:
            logger.exception("AST data file was not found: %s", self.ast_data_path)
            raise
        except json.JSONDecodeError:
            logger.exception("AST data file contains invalid JSON: %s", self.ast_data_path)
            raise
        except OSError:
            logger.exception("Unable to read AST data file: %s", self.ast_data_path)
            raise

        if not isinstance(ast_data, dict):
            raise ValueError("AST data must be a JSON object.")

        return ast_data

    def _build_file_context(self, file_data: dict[str, Any]) -> dict[str, Any]:
        """Build one LLM-ready context entry for a parsed Python file."""
        file_path = str(file_data.get("file_path", "unknown"))
        module_docstring = file_data.get("module_docstring")
        classes = file_data.get("classes", [])
        functions = file_data.get("standalone_functions", [])
        imports = file_data.get("imports", [])
        symbols = self._collect_symbols(file_data)
        allowed_symbol_ids = sorted({str(item["symbol_id"]) for item in symbols if item.get("symbol_id")})
        raw_code_snippet = self._read_raw_code(ast_data_root=self._repository_path, file_path=file_path)

        class_names = self._extract_names(classes)
        method_names = self._extract_method_names(classes)
        function_names = self._extract_names(functions)
        imported_modules = self._extract_imported_modules(imports)

        context_text = self._format_context_text(
            file_path=file_path,
            module_docstring=module_docstring if isinstance(module_docstring, str) else None,
            class_names=class_names,
            method_names=method_names,
            function_names=function_names,
            imported_modules=imported_modules,
            total_lines_of_code=int(file_data.get("total_lines_of_code", 0)),
            symbols=symbols,
        )

        return {
            "file_path": file_path,
            "module_name": str(file_data.get("module_name", "")),
            "context": context_text,
            "allowed_symbol_ids": allowed_symbol_ids,
            "raw_code_snippet": raw_code_snippet,
        }

    @property
    def _repository_path(self) -> Path:
        """Repository root recorded by the parser, when available."""
        if not hasattr(self, "_repository_root"):
            ast_data = self._load_ast_data()
            self._repository_root = Path(str(ast_data.get("repository_path", "."))).expanduser()
        return self._repository_root

    def _read_raw_code(self, ast_data_root: Path, file_path: str) -> str:
        """Read a file's source for raw-code baseline ablations."""
        try:
            return (ast_data_root / file_path).read_text(encoding="utf-8")[:12000]
        except (OSError, UnicodeDecodeError):
            logger.warning("Unable to read raw source for context: %s", file_path)
            return ""

    def _collect_symbols(self, file_data: dict[str, Any]) -> list[dict[str, Any]]:
        """Flatten module, class, method, and function metadata for formatting."""
        symbols: list[dict[str, Any]] = []
        if file_data.get("symbol_id"):
            symbols.append({
                "symbol_id": file_data["symbol_id"], "name": file_data.get("module_name", "__module__"),
                "symbol_type": "module", "start_line": file_data.get("start_line", 1),
                "end_line": file_data.get("end_line", 1), "arguments": [],
                "docstring": file_data.get("module_docstring"), "calls": [],
            })
        for cls in file_data.get("classes", []) if isinstance(file_data.get("classes"), list) else []:
            if not isinstance(cls, dict):
                continue
            symbols.append(cls)
            symbols.extend(m for m in cls.get("methods", []) if isinstance(m, dict))
        symbols.extend(f for f in file_data.get("standalone_functions", []) if isinstance(f, dict))
        return symbols

    def _format_context_text(
        self,
        file_path: str,
        module_docstring: str | None,
        class_names: list[str],
        method_names: list[str],
        function_names: list[str],
        imported_modules: list[str],
        total_lines_of_code: int,
        symbols: list[dict[str, Any]] | None = None,
    ) -> str:
        """Format extracted metadata into concise natural language."""
        lines = [
            f"File '{file_path}' contains {total_lines_of_code} lines of code.",
            f"It defines {len(class_names)} class(es): {self._format_names(class_names)}.",
            f"Across those classes, it defines {len(method_names)} method(s): {self._format_names(method_names)}.",
            f"It defines {len(function_names)} standalone function(s): {self._format_names(function_names)}.",
            f"It imports: {self._format_names(imported_modules)}.",
        ]

        if module_docstring:
            lines.insert(1, f"Module purpose: {module_docstring}")

        for symbol in symbols or []:
            symbol_id = symbol.get("symbol_id")
            if not isinstance(symbol_id, str) or not symbol_id:
                continue
            start = symbol.get("start_line", symbol.get("line_number", 1))
            end = symbol.get("end_line", start)
            name = str(symbol.get("name", ""))
            arguments = symbol.get("arguments", [])
            signature = (
                f"{name}({', '.join(str(arg) for arg in arguments)})"
                if symbol.get("symbol_type") in {"function", "method"}
                else name
            )
            calls = symbol.get("calls", [])
            docstring = symbol.get("docstring")
            detail = f"[{symbol_id}] lines {start}-{end}; signature: {signature}; calls: {', '.join(calls) if calls else 'none'}"
            if isinstance(docstring, str) and docstring:
                detail += f"; docstring: {docstring[:500]}{'…' if len(docstring) > 500 else ''}"
            lines.append(detail)

        return "\n".join(lines)

    def _extract_names(self, items: Any) -> list[str]:
        """Extract ``name`` values from a list of dictionaries."""
        if not isinstance(items, list):
            return []

        return [
            str(item["name"])
            for item in items
            if isinstance(item, dict) and item.get("name")
        ]

    def _extract_method_names(self, classes: Any) -> list[str]:
        """Extract method names from class metadata."""
        if not isinstance(classes, list):
            return []

        method_names: list[str] = []

        for class_data in classes:
            if not isinstance(class_data, dict):
                continue

            class_name = str(class_data.get("name", "UnknownClass"))
            methods = class_data.get("methods", [])

            if not isinstance(methods, list):
                continue

            method_names.extend(
                f"{class_name}.{method['name']}"
                for method in methods
                if isinstance(method, dict) and method.get("name")
            )

        return method_names

    def _extract_imported_modules(self, imports: Any) -> list[str]:
        """Extract imported module names from import metadata."""
        if not isinstance(imports, list):
            return []

        imported_modules: list[str] = []

        for import_data in imports:
            if not isinstance(import_data, dict):
                continue

            module = import_data.get("module")
            name = import_data.get("name")

            if module and name:
                imported_modules.append(f"{module}.{name}")
            elif module:
                imported_modules.append(str(module))
            elif name:
                imported_modules.append(str(name))

        return sorted(set(imported_modules))

    def _format_names(self, names: list[str]) -> str:
        """Format a list of names for readable context text."""
        if not names:
            return "none"

        return ", ".join(names)

    def _save_results(self, result: dict[str, Any]) -> None:
        """Persist generated contexts to the configured output file."""
        try:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            self.output_path.write_text(
                json.dumps(result, indent=4, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError:
            logger.exception("Unable to save context data: %s", self.output_path)
            raise

        logger.info("Context data saved to: %s", self.output_path)
