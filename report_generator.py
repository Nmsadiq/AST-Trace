"""Markdown documentation generation for the AI-Code-Summarizer project.

This module implements Phase 6 of the research prototype. It combines
repository, module, and file summaries into a professional Markdown document.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any


logger = logging.getLogger(__name__)


class DocumentationGenerator:
    """Generate Markdown documentation from AI-produced summary artifacts."""

    AI_MODEL_USED = "gemini-flash-lite-latest"

    def __init__(
        self,
        output_dir: str | Path,
    ) -> None:
        """Initialize the documentation generator.

        Args:
            output_dir: Repository-specific directory containing pipeline artifacts.
        """
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.repository_summary_path = self.output_dir / "repository_summary.json"
        self.module_summaries_path = self.output_dir / "module_summaries.json"
        self.file_summaries_path = self.output_dir / "file_summaries.json"
        self.symbol_registry_path = self.output_dir / "symbol_registry.json"
        self.output_path = self.output_dir / "documentation.md"

    def generate(self) -> str:
        """Generate and save the Markdown documentation.

        Returns:
            The generated Markdown document as a string.

        Raises:
            OSError: If output cannot be written.
        """
        logger.info("Starting Markdown documentation generation")

        repository_summary = self._load_json(self.repository_summary_path, {})
        module_summaries = self._load_json(self.module_summaries_path, {})
        file_summaries = self._load_json(self.file_summaries_path, {})
        symbol_registry = self._load_json(self.symbol_registry_path, {})

        if not isinstance(repository_summary, dict):
            repository_summary = {}
        if not isinstance(module_summaries, dict):
            module_summaries = {}
        if not isinstance(file_summaries, dict):
            file_summaries = {}

        markdown = self._build_markdown(
            repository_summary=repository_summary,
            module_summaries=module_summaries,
            file_summaries=file_summaries,
            symbol_registry=symbol_registry if isinstance(symbol_registry, dict) else {},
        )
        self._save_markdown(markdown)

        logger.info("Markdown documentation saved to: %s", self.output_path)
        return markdown

    def _load_json(self, input_path: Path, default: Any) -> Any:
        """Load a JSON artifact, returning a default value if it is unavailable."""
        try:
            with input_path.open("r", encoding="utf-8") as file:
                return json.load(file)
        except FileNotFoundError:
            logger.warning("Summary artifact not found, continuing: %s", input_path)
            return default
        except json.JSONDecodeError:
            logger.warning("Summary artifact is invalid JSON, continuing: %s", input_path)
            return default
        except OSError:
            logger.exception("Unable to read summary artifact: %s", input_path)
            return default

    def _build_markdown(
        self,
        repository_summary: dict[str, Any],
        module_summaries: dict[str, Any],
        file_summaries: dict[str, Any],
        symbol_registry: dict[str, Any] | None = None,
    ) -> str:
        """Build the full Markdown documentation document."""
        sections = [
            "# AI Generated Documentation",
            "",
            "## Project Overview",
            "",
            self._project_overview(repository_summary),
            "",
            "## Repository Summary",
            "",
            self._claims_markdown(repository_summary, symbol_registry or {}, "Repository summary is not available."),
            "",
            "## Module Summaries",
            "",
            self._module_summaries_markdown(module_summaries, symbol_registry or {}),
            "",
            "## File Summaries",
            "",
            self._file_summaries_markdown(file_summaries, symbol_registry or {}),
            "",
            "## Architecture Overview",
            "",
            self._architecture_overview(),
            "",
            "## Generated Information",
            "",
            self._generated_information(file_summaries, module_summaries),
            "",
            "## Future Improvements",
            "",
            self._future_improvements(),
            "",
        ]

        return "\n".join(sections)

    def _project_overview(self, repository_summary: dict[str, Any]) -> str:
        """Return the project overview section."""
        sections = self._parse_sections(str(repository_summary.get("raw_response", "")))
        overview = sections.get("Overall Purpose") or repository_summary.get("summary")

        if overview:
            return str(overview)

        return (
            "This project generates AI-assisted documentation by scanning a Python "
            "repository, extracting structural code metadata, building LLM-ready "
            "context, and producing file, module, and repository summaries."
        )

    def _module_summaries_markdown(self, module_summaries: dict[str, Any], symbol_registry: dict[str, Any] | None = None) -> str:
        """Return Markdown for all module summaries."""
        if not module_summaries:
            return "No module summaries are available."

        blocks: list[str] = []

        for module_name, summary_data in sorted(module_summaries.items()):
            if not isinstance(summary_data, dict):
                summary_data = {}

            sections = self._parse_sections(str(summary_data.get("raw_response", "")))
            files = summary_data.get("files", [])
            file_names = ", ".join(str(file_name) for file_name in files) if isinstance(files, list) else "Not available"

            blocks.extend(
                [
                    f"### {module_name}",
                    "",
                    f"- **Module Name:** {module_name}",
                    f"- **Files Included:** {file_names}",
                    self._claims_markdown(summary_data, symbol_registry or {}, sections.get('Module Purpose') or 'Not available.'),
                    "",
                ]
            )

        return "\n".join(blocks).rstrip()

    def _file_summaries_markdown(self, file_summaries: dict[str, Any], symbol_registry: dict[str, Any] | None = None) -> str:
        """Return Markdown for all file summaries."""
        if not file_summaries:
            return "No file summaries are available."

        blocks: list[str] = []

        for file_name, summary_data in sorted(file_summaries.items()):
            if not isinstance(summary_data, dict):
                summary_data = {}

            sections = self._parse_sections(str(summary_data.get("raw_response", "")))

            blocks.extend(
                [
                    f"### {file_name}",
                    "",
                    f"- **File Name:** {file_name}",
                    self._claims_markdown(summary_data, symbol_registry or {}, summary_data.get('overall_summary') or 'Not available.'),
                    "",
                ]
            )

        return "\n".join(blocks).rstrip()

    def _claims_markdown(self, summary: dict[str, Any], registry: dict[str, Any], fallback: str) -> str:
        """Render numbered claims with deterministically resolved citations."""
        claims = summary.get("claims", [])
        lines: list[str] = []
        if not isinstance(claims, list) or not claims:
            purpose = summary.get("purpose")
            overview = summary.get("overall_summary") or summary.get("summary")
            if purpose:
                lines.append(f"**Purpose:** {purpose}")
            if overview:
                lines.append(f"**Summary:** {overview}")
            if not lines:
                lines.append(fallback)
            return "\n".join(lines)
        for index, claim in enumerate(claims, start=1):
            if not isinstance(claim, dict):
                continue
            evidence_ids = claim.get("evidence_ids", [])
            if not isinstance(evidence_ids, list):
                evidence_ids = []
            verified = bool(evidence_ids) and all(isinstance(sid, str) and sid in registry for sid in evidence_ids)
            citations = []
            for sid in evidence_ids:
                record = registry.get(sid, {}) if isinstance(sid, str) else {}
                if isinstance(record, dict):
                    start = record.get("start_line", 1); end = record.get("end_line", start)
                    citations.append(f"{sid} (L{start}-L{end})")
                else:
                    citations.append(str(sid))
            status = "Verified" if verified else "Unverified"
            citation_text = "; ".join(citations) if citations else "No evidence cited"
            lines.append(f"{index}. **{status}:** {claim.get('claim', '')} — {citation_text}")
        return "\n".join(lines)

    def _architecture_overview(self) -> str:
        """Return the fixed architecture overview section."""
        return (
            "The system follows a staged documentation pipeline: Repository Scanner "
            "discovers Python files and repository structure; AST Parser extracts "
            "code elements such as imports, classes, methods, functions, and "
            "docstrings; Context Builder converts AST metadata into compact "
            "LLM-ready descriptions; Gemini Summarizer generates file-level "
            "summaries; Hierarchical Summarizer aggregates file summaries into "
            "module and repository summaries; DocumentationGenerator produces the "
            "final Markdown documentation artifact."
        )

    def _generated_information(
        self,
        file_summaries: dict[str, Any],
        module_summaries: dict[str, Any],
    ) -> str:
        """Return generation metadata as Markdown."""
        generated_date = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")

        return "\n".join(
            [
                f"- **Generated Date:** {generated_date}",
                f"- **Total Files:** {len(file_summaries)}",
                f"- **Total Modules:** {len(module_summaries)}",
                f"- **AI Model Used:** {self.AI_MODEL_USED}",
            ]
        )

    def _future_improvements(self) -> str:
        """Return future improvement ideas."""
        return "\n".join(
            [
                "- Add IDE extension integration for interactive documentation generation.",
                "- Generate class-level and function-level documentation sections.",
                "- Add diagram generation for module dependencies and execution flow.",
                "- Cache successful AI responses to reduce API usage and improve repeatability.",
                "- Add evaluation metrics for summary quality, completeness, and factual consistency.",
            ]
        )

    def _summary_text(self, summary_data: dict[str, Any], fallback: str) -> str:
        """Return the best available summary text from a summary dictionary."""
        summary = summary_data.get("summary") or summary_data.get("raw_response")
        if summary:
            return str(summary)
        return fallback

    def _parse_sections(self, raw_response: str) -> dict[str, str]:
        """Parse sectioned AI output into a dictionary."""
        known_sections = {
            "Purpose",
            "Main Classes",
            "Main Functions",
            "Responsibilities",
            "Dependencies",
            "Overall Summary",
            "Module Purpose",
            "Files Included",
            "Main Responsibilities",
            "Key Components",
            "Overall Function",
            "Overall Purpose",
            "Architecture Overview",
            "Major Modules",
            "Main Functionalities",
            "Design Highlights",
        }
        parsed_sections: dict[str, str] = {}
        current_section: str | None = None
        current_lines: list[str] = []

        for line in raw_response.splitlines():
            stripped_line = line.strip()
            section_name = stripped_line.rstrip(":")

            if stripped_line.endswith(":") and section_name in known_sections:
                if current_section is not None:
                    parsed_sections[current_section] = " ".join(current_lines).strip()
                current_section = section_name
                current_lines = []
                continue

            if current_section is not None and stripped_line:
                current_lines.append(stripped_line)

        if current_section is not None:
            parsed_sections[current_section] = " ".join(current_lines).strip()

        return parsed_sections

    def _save_markdown(self, markdown: str) -> None:
        """Save Markdown documentation to disk."""
        try:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            self.output_path.write_text(markdown, encoding="utf-8")
        except OSError:
            logger.exception("Unable to save Markdown documentation: %s", self.output_path)
            raise
