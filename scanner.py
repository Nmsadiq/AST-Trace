"""Repository scanning utilities for the AI-Code-Summarizer project.

This module implements Phase 1 of the research prototype: discovering Python
source files and recording the repository layout. It deliberately avoids AST
parsing, semantic analysis, or summarization.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any


logger = logging.getLogger(__name__)


class RepositoryScanner:
    """Scan a local repository and export its Python file structure."""

    DEFAULT_EXCLUDED_DIRECTORIES = {
        ".git",
        ".hg",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".venv",
        "__pycache__",
        "output",
        "venv",
    }

    def __init__(
        self,
        repository_path: str | Path,
        output_dir: str | Path,
        excluded_directories: set[str] | None = None,
    ) -> None:
        """Initialize the scanner.

        Args:
            repository_path: Path to the local repository that should be scanned.
            output_dir: Repository-specific directory where scan results are saved.
            excluded_directories: Optional directory names to exclude from scans.

        Raises:
            ValueError: If the repository path does not exist or is not a directory.
        """
        self.repository_path = Path(repository_path).expanduser().resolve()
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.output_path = self.output_dir / "repository_structure.json"
        self.excluded_directories = (
            excluded_directories
            if excluded_directories is not None
            else self.DEFAULT_EXCLUDED_DIRECTORIES
        )

        self._validate_repository_path()

    def scan(self) -> dict[str, Any]:
        """Scan the repository and save the discovered structure as JSON.

        Returns:
            A dictionary containing repository metadata, folder count, Python file
            count, and a nested repository structure.

        Raises:
            OSError: If the repository cannot be scanned or output cannot be saved.
        """
        logger.info("Starting repository scan: %s", self.repository_path)

        try:
            structure = self._scan_directory(self.repository_path)
            result = {
                "repository_name": self.repository_path.name,
                "repository_path": str(self.repository_path),
                "total_folders": self._count_folders(structure),
                "total_python_files": self._count_python_files(structure),
                "structure": structure,
            }
            self._save_results(result)
        except OSError:
            logger.exception("Repository scan failed: %s", self.repository_path)
            raise

        logger.info(
            "Repository scan completed: %s folders, %s Python files",
            result["total_folders"],
            result["total_python_files"],
        )
        return result

    def _validate_repository_path(self) -> None:
        """Validate that the repository path points to an existing directory."""
        if not self.repository_path.exists():
            raise ValueError(f"Repository path does not exist: {self.repository_path}")

        if not self.repository_path.is_dir():
            raise ValueError(f"Repository path is not a directory: {self.repository_path}")

    def _scan_directory(self, directory_path: Path) -> dict[str, Any]:
        """Recursively scan a directory and return its nested structure."""
        logger.debug("Scanning directory: %s", directory_path)

        directory_node: dict[str, Any] = {
            "name": directory_path.name,
            "type": "directory",
            "path": self._relative_path(directory_path),
            "children": [],
        }

        try:
            entries = sorted(directory_path.iterdir(), key=lambda path: (path.is_file(), path.name.lower()))
        except OSError:
            logger.exception("Unable to read directory: %s", directory_path)
            raise

        for entry in entries:
            if entry.is_dir():
                if entry.name in self.excluded_directories:
                    logger.debug("Skipping excluded directory: %s", entry)
                    continue
                directory_node["children"].append(self._scan_directory(entry))
                continue

            if entry.is_file() and entry.suffix == ".py":
                directory_node["children"].append(
                    {
                        "name": entry.name,
                        "type": "file",
                        "path": self._relative_path(entry),
                    }
                )

        return directory_node

    def _relative_path(self, path: Path) -> str:
        """Return a POSIX-style path relative to the scanned repository."""
        if path == self.repository_path:
            return "."
        return path.relative_to(self.repository_path).as_posix()

    def _count_folders(self, node: dict[str, Any]) -> int:
        """Count all folders below the repository root in a structure node."""
        children = node.get("children", [])
        return sum(
            1 + self._count_folders(child)
            for child in children
            if child.get("type") == "directory"
        )

    def _count_python_files(self, node: dict[str, Any]) -> int:
        """Count Python files in a structure node."""
        children = node.get("children", [])
        return sum(
            1
            if child.get("type") == "file"
            else self._count_python_files(child)
            for child in children
        )

    def _save_results(self, result: dict[str, Any]) -> None:
        """Persist scan results to the configured JSON output file."""
        output_file = self.output_path

        try:
            output_file.parent.mkdir(parents=True, exist_ok=True)
            output_file.write_text(
                json.dumps(result, indent=4, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError:
            logger.exception("Unable to save repository structure: %s", output_file)
            raise

        logger.info("Repository structure saved to: %s", output_file)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )

    repository_path = Path.cwd()
    scanner = RepositoryScanner(
        repository_path,
        repository_path / "output" / repository_path.name,
    )
    scanner.scan()
