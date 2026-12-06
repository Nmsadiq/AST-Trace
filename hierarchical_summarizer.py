"""Hierarchical summarization for the AI-Code-Summarizer project.

This module implements Phase 5 of the research prototype. It aggregates
file-level summaries into module-level summaries, then combines those module
summaries into a repository-level summary.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from gemini_rate_limiter import GeminiRateLimiter


logger = logging.getLogger(__name__)


class HierarchicalSummarizer:
    """Generate module and repository summaries from file-level summaries."""

    MODEL_NAME = "gemini-flash-lite-latest"
    MODULE_PROMPT_TEMPLATE = '''Return JSON only: {{"purpose": str, "claims": [{{"claim": str, "evidence_ids": [str]}}], "overall_summary": str}}.
Every claim must cite 1-4 exact symbol_id strings from CHILD_EVIDENCE_POOL. No other IDs.
Module: {module_name}
CHILD_EVIDENCE_POOL: {child_evidence_pool}
File summaries: {file_summaries}'''
    REPOSITORY_PROMPT_TEMPLATE = '''Return JSON only: {{"purpose": str, "claims": [{{"claim": str, "evidence_ids": [str]}}], "overall_summary": str}}.
Every claim must cite 1-4 exact symbol_id strings from MODULE_EVIDENCE_POOL. No other IDs.
MODULE_EVIDENCE_POOL: {module_evidence_pool}
Module summaries: {module_summaries}'''

    def __init__(
        self,
        output_dir: str | Path,
        env_path: str | Path = ".env",
        api_key_variable: str = "GEMINI_API_KEY",
    ) -> None:
        """Initialize the hierarchical summarizer.

        Args:
            output_dir: Repository-specific directory containing pipeline artifacts.
            env_path: Path to the environment file containing the Gemini API key.
            api_key_variable: Environment variable name for the Gemini API key.
        """
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.file_summaries_path = self.output_dir / "file_summaries.json"
        self.module_output_path = self.output_dir / "module_summaries.json"
        self.repository_output_path = self.output_dir / "repository_summary.json"
        self.registry_path = self.output_dir / "symbol_registry.json"
        self.env_path = Path(env_path)
        self.api_key_variable = api_key_variable
        self.client = self._create_client()

    def summarize(self) -> dict[str, Any]:
        """Generate module summaries and one repository summary.

        Returns:
            A dictionary containing module summaries and the repository summary.

        Raises:
            FileNotFoundError: If file summaries cannot be found.
            json.JSONDecodeError: If file summaries are invalid JSON.
            OSError: If input or output files cannot be accessed.
            ValueError: If file summaries have an invalid shape.
        """
        logger.info("Starting hierarchical summarization: %s", self.file_summaries_path)

        file_summaries = self._load_file_summaries()
        self.symbol_registry = self._load_json(self.registry_path)
        grouped_summaries = self._group_by_parent_module(file_summaries)
        module_summaries = self._summarize_modules(grouped_summaries)
        self._save_json(self.module_output_path, module_summaries)

        repository_summary = self._summarize_repository(module_summaries)
        self._save_json(self.repository_output_path, repository_summary)

        logger.info(
            "Hierarchical summarization completed: %s modules summarized",
            len(module_summaries),
        )

        return {
            "module_summaries": module_summaries,
            "repository_summary": repository_summary,
        }

    def _create_client(self) -> Any:
        """Create a Gemini client using credentials loaded from ``.env``."""
        try:
            from dotenv import load_dotenv
            from google import genai
            from google.genai import types
        except ImportError as error:
            raise ImportError(
                "Missing Gemini dependencies. Install them with: "
                "pip install google-genai python-dotenv"
            ) from error

        load_dotenv(self.env_path)
        api_key = os.getenv(self.api_key_variable) or os.getenv("GOOGLE_API_KEY")

        if not api_key:
            raise ValueError(
                f"Gemini API key not found. Add {self.api_key_variable}=... "
                "or GOOGLE_API_KEY=... to your .env file."
            )

        return genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(api_version="v1beta"),
        )

    def _load_file_summaries(self) -> dict[str, dict[str, str]]:
        """Load file summaries from disk."""
        try:
            with self.file_summaries_path.open("r", encoding="utf-8") as file:
                file_summaries = json.load(file)
        except FileNotFoundError:
            logger.exception("File summaries were not found: %s", self.file_summaries_path)
            raise
        except json.JSONDecodeError:
            logger.exception("File summaries contain invalid JSON: %s", self.file_summaries_path)
            raise
        except OSError:
            logger.exception("Unable to read file summaries: %s", self.file_summaries_path)
            raise

        if not isinstance(file_summaries, dict):
            raise ValueError("File summaries must be a JSON object.")

        return {
            str(file_path): summary
            for file_path, summary in file_summaries.items()
            if isinstance(summary, dict)
        }

    def _group_by_parent_module(
        self,
        file_summaries: dict[str, dict[str, str]],
    ) -> dict[str, dict[str, dict[str, str]]]:
        """Group file summaries by their parent folder or root module."""
        grouped_summaries: dict[str, dict[str, dict[str, str]]] = {}

        for file_path, summary in file_summaries.items():
            module_name = self._parent_module_name(file_path)
            grouped_summaries.setdefault(module_name, {})[file_path] = summary

        return grouped_summaries

    def _parent_module_name(self, file_path: str) -> str:
        """Return the parent folder/module name for a file path."""
        path = Path(file_path)

        if path.parent == Path("."):
            return "root"

        return path.parent.as_posix().replace("/", ".")

    def _summarize_modules(
        self,
        grouped_summaries: dict[str, dict[str, dict[str, str]]],
    ) -> dict[str, dict[str, Any]]:
        """Generate summaries for each module group."""
        module_summaries: dict[str, dict[str, Any]] = {}

        for module_name, summaries in grouped_summaries.items():
            try:
                raw_response = self._generate_with_retry(
                    self.MODULE_PROMPT_TEMPLATE.format(
                        module_name=module_name,
                        file_summaries=self._format_file_summaries(summaries),
                        child_evidence_pool=json.dumps(sorted({sid for item in summaries.values() for sid in item.get("valid_in_file_ids", [])}), ensure_ascii=False),
                    )
                )
                parsed = self._parse_json_summary(raw_response)
                pool = sorted({sid for item in summaries.values() for sid in item.get("valid_in_file_ids", [])})
                self._validate_higher_claims(parsed, pool)
                module_summaries[module_name] = {
                    "files": sorted(summaries.keys()),
                    **parsed,
                    "summary": parsed.get("overall_summary", ""), "raw_response": raw_response,
                }
                logger.info("Generated module summary for: %s", module_name)
            except Exception as error:
                logger.error(
                    "Failed to summarize module %s. Continuing with next module: %s",
                    module_name,
                    error,
                )
                module_summaries[module_name] = {
                    "files": sorted(summaries.keys()),
                    "summary": "",
                    "purpose": "", "claims": [], "preserved_from_child_ids": [],
                    "valid_in_repo_ids": [], "hallucinated_ids": [], "is_preserved": False,
                    "is_resolvable": False, "telemetry": {"prompt_tokens": 0, "output_tokens": 0, "latency_ms": 0},
                    "raw_response": f"Module summary generation failed: {error}",
                }

        return module_summaries

    def _summarize_repository(
        self,
        module_summaries: dict[str, dict[str, Any]],
    ) -> dict[str, str]:
        """Generate a repository-level summary from module summaries."""
        try:
            pool = sorted({sid for item in module_summaries.values() for sid in item.get("valid_in_repo_ids", [])})
            raw_response = self._generate_with_retry(
                self.REPOSITORY_PROMPT_TEMPLATE.format(
                    module_summaries=self._format_module_summaries(module_summaries),
                    module_evidence_pool=json.dumps(pool, ensure_ascii=False),
                )
            )
            parsed = self._parse_json_summary(raw_response)
            self._validate_higher_claims(parsed, pool)
            return {
                **parsed, "summary": parsed.get("overall_summary", ""),
                "raw_response": raw_response,
            }
        except Exception as error:
            logger.error("Failed to generate repository summary: %s", error)
            return {
                "summary": "",
                "purpose": "", "claims": [], "preserved_from_child_ids": [],
                "valid_in_repo_ids": [], "hallucinated_ids": [], "is_preserved": False,
                "is_resolvable": False, "telemetry": {"prompt_tokens": 0, "output_tokens": 0, "latency_ms": 0},
                "raw_response": f"Repository summary generation failed: {error}",
            }

    def _generate_with_retry(self, prompt: str) -> str:
        """Generate Gemini text, respecting API-provided retry delays."""
        last_error: Exception | None = None

        for attempt in range(1, 4):
            try:
                return self._generate(prompt)
            except Exception as error:
                last_error = error
                logger.warning("Gemini API request failed on attempt %s: %s", attempt, error)
                if "429" in str(error) or "RESOURCE_EXHAUSTED" in str(error):
                    GeminiRateLimiter.defer_after_rate_limit(error)

        if last_error is not None:
            raise last_error

        raise RuntimeError("Gemini summary generation failed unexpectedly.")

    def _generate(self, prompt: str) -> str:
        """Send a prompt to Gemini and return response text."""
        from google.genai import types
        started = time.perf_counter()
        GeminiRateLimiter.wait_for_slot()
        response = self.client.models.generate_content(
            model=self.MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.1),
        )

        response_text = getattr(response, "text", None)
        if not response_text:
            raise ValueError("Gemini returned an empty response.")

        usage = getattr(response, "usage_metadata", None)
        self._last_telemetry = {"prompt_tokens": int(getattr(usage, "prompt_token_count", 0) or 0),
            "output_tokens": int(getattr(usage, "candidates_token_count", 0) or 0),
            "latency_ms": round((time.perf_counter() - started) * 1000, 2)}
        return str(response_text).strip()

    def _load_json(self, path: Path) -> dict[str, Any]:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else {}
        except (OSError, json.JSONDecodeError):
            logger.warning("Unable to load evidence registry: %s", path)
            return {}

    def _parse_json_summary(self, raw: str) -> dict[str, Any]:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = {}
        if not isinstance(parsed, dict): parsed = {}
        claims = parsed.get("claims", [])
        return {"purpose": str(parsed.get("purpose", "")), "claims": claims if isinstance(claims, list) else [],
                "overall_summary": str(parsed.get("overall_summary", "")),
                "telemetry": getattr(self, "_last_telemetry", {"prompt_tokens": 0, "output_tokens": 0, "latency_ms": 0})}

    def _validate_higher_claims(self, summary: dict[str, Any], child_pool: list[str]) -> None:
        repo_ids = set(self.symbol_registry)
        child_ids = set(child_pool)
        preserved: set[str] = set(); valid: set[str] = set(); hallucinated: set[str] = set()
        claims = summary.get("claims", [])
        for claim in claims:
            if not isinstance(claim, dict): continue
            ids = claim.get("evidence_ids", [])
            if not isinstance(ids, list): ids = []
            for sid in ids:
                if not isinstance(sid, str):
                    continue
                if sid in child_ids: preserved.add(sid)
                if sid in repo_ids: valid.add(sid)
                else: hallucinated.add(sid)
        summary["preserved_from_child_ids"] = sorted(preserved)
        summary["valid_in_repo_ids"] = sorted(valid)
        summary["hallucinated_ids"] = sorted(hallucinated)
        evidence_lists = [claim.get("evidence_ids", []) if isinstance(claim, dict) else [] for claim in claims]
        evidence_lists = [ids if isinstance(ids, list) else [] for ids in evidence_lists]
        summary["is_preserved"] = bool(claims) and not hallucinated and all(
            1 <= len(ids) <= 4 and all(isinstance(sid, str) and sid in child_ids for sid in ids)
            for ids in evidence_lists)
        summary["is_resolvable"] = bool(claims) and not hallucinated and all(
            bool(ids) and all(isinstance(sid, str) and sid in repo_ids for sid in ids)
            for ids in evidence_lists)

    def _format_file_summaries(self, summaries: dict[str, dict[str, str]]) -> str:
        """Format file summaries as compact prompt input."""
        blocks = []

        for file_path, summary in sorted(summaries.items()):
            purpose = summary.get("purpose", "")
            overview = summary.get("overall_summary", summary.get("summary", ""))
            raw_response = summary.get("raw_response", "")
            text = overview or raw_response
            claims = json.dumps(summary.get("claims", []), ensure_ascii=False)
            blocks.append(f"File: {file_path}\nPurpose: {purpose}\nClaims: {claims}\nSummary: {text}")

        return "\n\n".join(blocks)

    def _format_module_summaries(self, module_summaries: dict[str, dict[str, Any]]) -> str:
        """Format module summaries as compact prompt input."""
        blocks = []

        for module_name, summary in sorted(module_summaries.items()):
            files = ", ".join(summary.get("files", []))
            text = str(summary.get("summary") or summary.get("raw_response", ""))
            claims = json.dumps(summary.get("claims", []), ensure_ascii=False)
            blocks.append(f"Module: {module_name}\nFiles: {files}\nClaims: {claims}\nSummary: {text}")

        return "\n\n".join(blocks)

    def _save_json(self, output_path: Path, data: dict[str, Any]) -> None:
        """Save a dictionary as formatted JSON."""
        try:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(data, indent=4, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError:
            logger.exception("Unable to save hierarchical summary output: %s", output_path)
            raise

        logger.info("Hierarchical summary output saved to: %s", output_path)
