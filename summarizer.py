"""Gemini summarization utilities for the AI-Code-Summarizer project.

This module implements Phase 4 of the research prototype. It reads structured
module contexts and uses Gemini to generate concise technical summaries.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from gemini_rate_limiter import GeminiRateLimiter


logger = logging.getLogger(__name__)


class GeminiSummarizer:
    """Generate file-level code summaries using Gemini."""

    MODEL_NAME = "gemini-flash-lite-latest"
    PROMPT_TEMPLATE = '''Analyze the supplied Python file and return JSON only with this exact shape:
{{"purpose": "string", "claims": [{{"claim": "string", "evidence_ids": ["symbol_id"]}}], "overall_summary": "string"}}.
Each factual claim must cite one or more exact symbol IDs from ALLOWED_SYMBOL_IDS. Never invent IDs.
ALLOWED_SYMBOL_IDS: {allowed_symbol_ids}
FILE CONTEXT:
{context}'''

    def __init__(
        self,
        output_dir: str | Path,
        env_path: str | Path = ".env",
        api_key_variable: str = "GEMINI_API_KEY",
        mode: str = "ast",
    ) -> None:
        """Initialize the Gemini summarizer.

        Args:
            output_dir: Repository-specific directory containing pipeline artifacts.
            env_path: Path to the environment file containing the API key.
            api_key_variable: Environment variable name for the Gemini API key.
        """
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.context_path = self.output_dir / "context.json"
        if mode not in {"ast", "raw"}:
            raise ValueError("mode must be 'ast' or 'raw'.")
        self.mode = mode
        self.output_path = self.output_dir / ("file_summaries.json" if mode == "ast" else "file_summaries_raw_baseline.json")
        self.registry_path = self.output_dir / "symbol_registry.json"
        self.env_path = Path(env_path)
        self.api_key_variable = api_key_variable
        self.client = self._create_client()

    def summarize(self) -> dict[str, dict[str, str]]:
        """Generate Gemini summaries for all file contexts.

        Returns:
            A dictionary keyed by file path, containing parsed summary fields and
            the raw Gemini response.

        Raises:
            FileNotFoundError: If context data cannot be found.
            json.JSONDecodeError: If context data is invalid JSON.
            OSError: If context data cannot be read or summaries cannot be saved.
            ValueError: If context data has an invalid shape.
        """
        logger.info("Starting Gemini summarization from context data: %s", self.context_path)

        context_data = self._load_context_data()
        contexts = context_data.get("contexts")

        if not isinstance(contexts, list):
            raise ValueError("Context data must contain a 'contexts' list.")

        summaries: dict[str, dict[str, str]] = {}

        for context_entry in contexts:
            if not isinstance(context_entry, dict):
                continue

            file_path = str(context_entry.get("file_path", "unknown.py"))
            context_text = str(context_entry.get("context", "")) if self.mode == "ast" else str(context_entry.get("raw_code_snippet", ""))
            allowed_ids = context_entry.get("allowed_symbol_ids", [])

            try:
                response = self._generate_summary_with_retry(context_text, allowed_ids)
                payload = self._build_summary_payload(response["text"])
                payload["telemetry"] = response["telemetry"]
                self._validate_claims(payload, allowed_ids)
                summaries[file_path] = payload
                logger.info("Generated Gemini summary for: %s", file_path)
            except Exception as error:
                logger.error("Failed to summarize %s. Continuing with next file: %s", file_path, error)
                summaries[file_path] = {
                    "purpose": "",
                    "summary": "",
                    "overall_summary": f"Summary generation failed: {error}",
                    "claims": [], "valid_in_file_ids": [], "valid_in_repo_ids": [],
                    "hallucinated_ids": [], "is_resolvable": False,
                    "telemetry": {"prompt_tokens": 0, "output_tokens": 0, "latency_ms": 0},
                }

        self._save_results(summaries)
        logger.info("Gemini summarization completed: %s files processed", len(summaries))
        return summaries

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

    def _load_context_data(self) -> dict[str, Any]:
        """Load context data from disk."""
        try:
            with self.context_path.open("r", encoding="utf-8") as file:
                context_data = json.load(file)
        except FileNotFoundError:
            logger.exception("Context data file was not found: %s", self.context_path)
            raise
        except json.JSONDecodeError:
            logger.exception("Context data file contains invalid JSON: %s", self.context_path)
            raise
        except OSError:
            logger.exception("Unable to read context data file: %s", self.context_path)
            raise

        if not isinstance(context_data, dict):
            raise ValueError("Context data must be a JSON object.")

        return context_data

    def _generate_summary_with_retry(self, context_text: str, allowed_ids: list[str]) -> dict[str, Any]:
        """Generate a Gemini summary, respecting API-provided retry delays."""
        last_error: Exception | None = None

        for attempt in range(1, 4):
            try:
                return self._generate_summary(context_text, allowed_ids)
            except Exception as error:
                last_error = error
                logger.warning("Gemini API request failed on attempt %s: %s", attempt, error)
                if "429" in str(error) or "RESOURCE_EXHAUSTED" in str(error):
                    GeminiRateLimiter.defer_after_rate_limit(error)

        if last_error is not None:
            raise last_error

        raise RuntimeError("Gemini summary generation failed unexpectedly.")

    def _generate_summary(self, context_text: str, allowed_ids: list[str]) -> dict[str, Any]:
        """Send one context prompt to Gemini and return the response text."""
        import time
        from google.genai import types
        prompt = self.PROMPT_TEMPLATE.format(context=context_text, allowed_symbol_ids=json.dumps(allowed_ids))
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
        return {"text": str(response_text).strip(), "telemetry": {
            "prompt_tokens": int(getattr(usage, "prompt_token_count", 0) or 0),
            "output_tokens": int(getattr(usage, "candidates_token_count", 0) or 0),
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        }}

    def _build_summary_payload(self, raw_response: str) -> dict[str, str]:
        """Build the saved summary payload from a raw Gemini response."""
        try:
            parsed = json.loads(raw_response)
        except json.JSONDecodeError:
            parsed = {"purpose": "", "claims": [], "overall_summary": raw_response}
        if not isinstance(parsed, dict):
            parsed = {"purpose": "", "claims": [], "overall_summary": raw_response}
        claims = parsed.get("claims", [])
        if not isinstance(claims, list):
            claims = []
        return {"purpose": str(parsed.get("purpose", "")), "claims": claims,
                "overall_summary": str(parsed.get("overall_summary", "")),
                "summary": str(parsed.get("overall_summary", ""))}

    def _validate_claims(self, payload: dict[str, Any], allowed_ids: Any) -> None:
        """Validate evidence references against file and repository registries."""
        file_ids = set(allowed_ids) if isinstance(allowed_ids, list) else set()
        try:
            registry = json.loads(self.registry_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            registry = {}
        repo_ids = set(registry) if isinstance(registry, dict) else set()
        valid_file: set[str] = set()
        valid_repo: set[str] = set()
        hallucinated: set[str] = set()
        for claim in payload.get("claims", []):
            if not isinstance(claim, dict):
                continue
            ids = claim.get("evidence_ids", [])
            if not isinstance(ids, list):
                ids = []
            for item in ids:
                if not isinstance(item, str):
                    continue
                if item in file_ids: valid_file.add(item)
                if item in repo_ids: valid_repo.add(item)
                if item not in repo_ids: hallucinated.add(item)
        payload["valid_in_file_ids"] = sorted(valid_file)
        payload["valid_in_repo_ids"] = sorted(valid_repo)
        payload["hallucinated_ids"] = sorted(hallucinated)
        payload["is_resolvable"] = bool(payload.get("claims")) and not hallucinated and all(
            isinstance(c, dict) and c.get("evidence_ids") and all(i in repo_ids for i in c["evidence_ids"])
            for c in payload.get("claims", [])
        )

    def _parse_sections(self, raw_response: str) -> dict[str, str]:
        """Parse Gemini's requested sectioned response into a dictionary."""
        section_names = {
            "Purpose",
            "Main Classes",
            "Main Functions",
            "Responsibilities",
            "Dependencies",
            "Overall Summary",
        }
        sections: dict[str, str] = {}
        current_section: str | None = None
        current_lines: list[str] = []

        for line in raw_response.splitlines():
            stripped_line = line.strip()
            section_name = stripped_line.rstrip(":")

            if section_name in section_names and stripped_line.endswith(":"):
                if current_section is not None:
                    sections[current_section] = " ".join(current_lines).strip()
                current_section = section_name
                current_lines = []
                continue

            if current_section is not None and stripped_line:
                current_lines.append(stripped_line)

        if current_section is not None:
            sections[current_section] = " ".join(current_lines).strip()

        return sections

    def _save_results(self, summaries: dict[str, dict[str, str]]) -> None:
        """Persist generated Gemini summaries to disk."""
        try:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            self.output_path.write_text(
                json.dumps(summaries, indent=4, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError:
            logger.exception("Unable to save Gemini summaries: %s", self.output_path)
            raise

        logger.info("Gemini summaries saved to: %s", self.output_path)
