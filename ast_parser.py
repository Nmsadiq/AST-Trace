"""AST parsing utilities for the AI-Code-Summarizer project.

This module implements Phase 2 of the research prototype. It consumes Python
files discovered by the repository scanner and extracts structural metadata
using Python's built-in ``ast`` module.
"""

from __future__ import annotations

import ast
import json
import logging
from pathlib import Path
from typing import Any


logger = logging.getLogger(__name__)


class ASTParser:
    """Parse Python files and extract AST-based structural metadata."""

    def __init__(
        self,
        repository_path: str | Path,
        repository_structure: dict[str, Any],
        output_dir: str | Path,
    ) -> None:
        """Initialize the parser.

        Args:
            repository_path: Local repository path scanned by ``RepositoryScanner``.
            repository_structure: Structure dictionary returned by the scanner.
            output_dir: Repository-specific directory where AST data is saved.

        Raises:
            ValueError: If the repository path does not exist or is not a directory.
        """
        self.repository_path = Path(repository_path).expanduser().resolve()
        self.repository_structure = repository_structure
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.output_path = self.output_dir / "ast_data.json"
        self.registry_path = self.output_dir / "symbol_registry.json"

        self._validate_repository_path()

    def parse(self) -> dict[str, Any]:
        """Parse all discovered Python files and save AST metadata as JSON.

        Returns:
            A dictionary containing parsed file data and skipped file details.

        Raises:
            OSError: If output data cannot be saved.
        """
        logger.info("Starting AST parsing for repository: %s", self.repository_path)

        parsed_files: list[dict[str, Any]] = []
        skipped_files: list[dict[str, str]] = []
        symbol_registry: dict[str, dict[str, Any]] = {}

        for relative_file_path in self._extract_python_file_paths(self.repository_structure):
            file_path = self.repository_path / relative_file_path

            try:
                file_data = self._parse_file(file_path)
                parsed_files.append(file_data)
                symbol_registry.update(file_data["symbol_registry"])
            except SyntaxError as error:
                logger.warning("Skipping file with invalid syntax: %s (%s)", file_path, error)
                skipped_files.append(
                    {
                        "file_path": relative_file_path,
                        "reason": f"SyntaxError: {error}",
                    }
                )
            except UnicodeDecodeError as error:
                logger.warning("Skipping unreadable file: %s (%s)", file_path, error)
                skipped_files.append(
                    {
                        "file_path": relative_file_path,
                        "reason": f"UnicodeDecodeError: {error}",
                    }
                )
            except OSError as error:
                logger.warning("Skipping inaccessible file: %s (%s)", file_path, error)
                skipped_files.append(
                    {
                        "file_path": relative_file_path,
                        "reason": f"OSError: {error}",
                    }
                )

        result = {
            "repository_name": self.repository_path.name,
            "repository_path": str(self.repository_path),
            "total_python_files_discovered": len(parsed_files) + len(skipped_files),
            "total_python_files_parsed": len(parsed_files),
            "total_python_files_skipped": len(skipped_files),
            "files": parsed_files,
            "skipped_files": skipped_files,
        }

        self._save_results(result)
        self._save_registry(symbol_registry)

        logger.info(
            "AST parsing completed: %s parsed, %s skipped",
            result["total_python_files_parsed"],
            result["total_python_files_skipped"],
        )
        return result

    def _validate_repository_path(self) -> None:
        """Validate that the repository path points to an existing directory."""
        if not self.repository_path.exists():
            raise ValueError(f"Repository path does not exist: {self.repository_path}")

        if not self.repository_path.is_dir():
            raise ValueError(f"Repository path is not a directory: {self.repository_path}")

    def _extract_python_file_paths(self, node: dict[str, Any]) -> list[str]:
        """Extract Python file paths from a repository structure node."""
        file_paths: list[str] = []

        if node.get("type") == "file" and str(node.get("path", "")).endswith(".py"):
            file_paths.append(str(node["path"]))
            return file_paths

        for child in node.get("children", []):
            file_paths.extend(self._extract_python_file_paths(child))

        return file_paths

    def _parse_file(self, file_path: Path) -> dict[str, Any]:
        """Parse a single Python file and return structured AST metadata."""
        logger.debug("Parsing Python file: %s", file_path)

        source_code = file_path.read_text(encoding="utf-8")
        syntax_tree = ast.parse(source_code, filename=str(file_path))

        relative_path = self._relative_path(file_path)
        module_symbol = {
            "symbol_id": f"{relative_path}::__module__",
            "symbol_type": "module",
            "name": self._module_name(file_path),
            "file_path": relative_path,
            "start_line": 1,
            "end_line": max(1, len(source_code.splitlines())),
            "arguments": [],
            "docstring": ast.get_docstring(syntax_tree),
            "calls": [],
        }
        classes = self._extract_classes(syntax_tree, relative_path)
        functions = self._extract_standalone_functions(syntax_tree, relative_path)
        records = [module_symbol]
        for class_data in classes:
            records.append({key: class_data[key] for key in ("symbol_id", "symbol_type", "name", "file_path", "start_line", "end_line", "arguments", "docstring", "calls")})
            records.extend(method for method in class_data["methods"])
        records.extend(functions)
        return {
            "module_name": self._module_name(file_path),
            "file_path": relative_path,
            "symbol_id": module_symbol["symbol_id"],
            "start_line": module_symbol["start_line"],
            "end_line": module_symbol["end_line"],
            "module_docstring": ast.get_docstring(syntax_tree),
            "total_lines_of_code": self._count_lines_of_code(source_code),
            "imports": self._extract_imports(syntax_tree),
            "classes": classes,
            "standalone_functions": functions,
            "symbol_registry": {record["symbol_id"]: record for record in records},
        }

    def _module_name(self, file_path: Path) -> str:
        """Return a dotted module name for a repository-relative Python file."""
        relative_path = file_path.relative_to(self.repository_path).with_suffix("")
        return ".".join(relative_path.parts)

    def _relative_path(self, file_path: Path) -> str:
        """Return a POSIX-style repository-relative file path."""
        return file_path.relative_to(self.repository_path).as_posix()

    def _count_lines_of_code(self, source_code: str) -> int:
        """Count non-empty, non-comment physical lines of code."""
        return sum(
            1
            for line in source_code.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )

    def _extract_imports(self, syntax_tree: ast.AST) -> list[dict[str, str | None]]:
        """Extract import statements from a parsed syntax tree."""
        imports: list[dict[str, str | None]] = []

        for node in ast.walk(syntax_tree):
            if isinstance(node, ast.Import):
                imports.extend(
                    {
                        "type": "import",
                        "module": alias.name,
                        "name": None,
                        "alias": alias.asname,
                    }
                    for alias in node.names
                )
            elif isinstance(node, ast.ImportFrom):
                module_name = "." * node.level + (node.module or "")
                imports.extend(
                    {
                        "type": "from_import",
                        "module": module_name,
                        "name": alias.name,
                        "alias": alias.asname,
                    }
                    for alias in node.names
                )

        return imports

    def _extract_classes(self, syntax_tree: ast.Module, relative_path: str = "") -> list[dict[str, Any]]:
        """Extract classes, class docstrings, and methods from a module."""
        classes: list[dict[str, Any]] = []

        for node in syntax_tree.body:
            if isinstance(node, ast.ClassDef):
                classes.append(
                    {
                        "name": node.name,
                        "symbol_id": f"{relative_path}::{node.name}",
                        "symbol_type": "class",
                        "file_path": relative_path,
                        "docstring": ast.get_docstring(node),
                        "line_number": node.lineno,
                        "start_line": node.lineno,
                        "end_line": getattr(node, "end_lineno", node.lineno),
                        "arguments": [],
                        "calls": [],
                        "methods": self._extract_methods(node, relative_path),
                    }
                )

        return classes

    def _extract_methods(self, class_node: ast.ClassDef, relative_path: str = "") -> list[dict[str, Any]]:
        """Extract methods declared directly inside a class."""
        methods: list[dict[str, Any]] = []

        for node in class_node.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                methods.append(self._function_data(node, f"{relative_path}::{class_node.name}.{node.name}", relative_path, "method"))

        return methods

    def _extract_standalone_functions(self, syntax_tree: ast.Module, relative_path: str = "") -> list[dict[str, Any]]:
        """Extract functions declared directly at module level."""
        functions: list[dict[str, Any]] = []

        for node in syntax_tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions.append(self._function_data(node, f"{relative_path}::{node.name}", relative_path, "function"))

        return functions

    def _function_data(
        self,
        function_node: ast.FunctionDef | ast.AsyncFunctionDef,
        symbol_id: str = "",
        relative_path: str = "",
        symbol_type: str = "function",
    ) -> dict[str, Any]:
        """Build a structured dictionary for a function or method node."""
        return {
            "name": function_node.name,
            "symbol_id": symbol_id,
            "symbol_type": symbol_type,
            "file_path": relative_path,
            "docstring": ast.get_docstring(function_node),
            "line_number": function_node.lineno,
            "start_line": function_node.lineno,
            "end_line": getattr(function_node, "end_lineno", function_node.lineno),
            "is_async": isinstance(function_node, ast.AsyncFunctionDef),
            "arguments": self._extract_arguments(function_node),
            "calls": self._extract_calls(function_node),
        }

    def _extract_calls(self, node: ast.AST) -> list[str]:
        """Return sorted, unique names used as call targets in a function."""
        names: set[str] = set()
        for child in ast.walk(node):
            if not isinstance(child, ast.Call):
                continue
            func = child.func
            parts: list[str] = []
            while isinstance(func, ast.Attribute):
                parts.append(func.attr)
                func = func.value
            if isinstance(func, ast.Name):
                parts.append(func.id)
                names.add(".".join(reversed(parts)))
            elif parts:
                names.add(".".join(reversed(parts)))
        return sorted(names)

    def _extract_arguments(
        self,
        function_node: ast.FunctionDef | ast.AsyncFunctionDef,
    ) -> list[str]:
        """Extract function argument names in declaration order."""
        arguments = function_node.args
        ordered_arguments = [
            *arguments.posonlyargs,
            *arguments.args,
            *arguments.kwonlyargs,
        ]

        argument_names = [argument.arg for argument in ordered_arguments]

        if arguments.vararg is not None:
            argument_names.append(f"*{arguments.vararg.arg}")

        if arguments.kwarg is not None:
            argument_names.append(f"**{arguments.kwarg.arg}")

        return argument_names

    def _save_results(self, result: dict[str, Any]) -> None:
        """Persist AST parsing results to the configured JSON output file."""
        output_file = self.output_path

        try:
            output_file.parent.mkdir(parents=True, exist_ok=True)
            output_file.write_text(
                json.dumps(result, indent=4, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError:
            logger.exception("Unable to save AST data: %s", output_file)
            raise

        logger.info("AST data saved to: %s", output_file)

    def _save_registry(self, registry: dict[str, dict[str, Any]]) -> None:
        """Persist the flat canonical symbol lookup keyed by symbol ID."""
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self.registry_path.write_text(json.dumps(registry, indent=4, ensure_ascii=False), encoding="utf-8")
        logger.info("Symbol registry saved to: %s", self.registry_path)
