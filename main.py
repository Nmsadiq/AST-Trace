"""Command-line entry point for the AI-Code-Summarizer prototype."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ast_parser import ASTParser
from context_builder import ContextBuilder
from hierarchical_summarizer import HierarchicalSummarizer
from report_generator import DocumentationGenerator
from scanner import RepositoryScanner
from summarizer import GeminiSummarizer


logger = logging.getLogger(__name__)


def configure_logging() -> None:
    """Configure project-wide logging for command-line execution."""
    log_directory = Path("logs")
    log_directory.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        handlers=[
            logging.FileHandler(log_directory / "pipeline.log", encoding="utf-8"),
        ],
    )


def print_header() -> None:
    """Print the command-line application header."""
    print("====================================")
    print("AI-Code-Summarizer")
    print("====================================")
    print(f"Selected Gemini Model: {GeminiSummarizer.MODEL_NAME}")
    print()


def print_step(message: str) -> None:
    """Print a pipeline step message."""
    print(message)


def print_completed() -> None:
    """Print a completed step marker."""
    print("✓ Completed")
    print()


def get_repository_path() -> Path:
    """Return the repository path supplied to the command-line interface."""
    parser = argparse.ArgumentParser(description="AI-Code-Summarizer")
    parser.add_argument(
        "repository",
        nargs="?",
        default=".",
        help="Path to the repository to summarize.",
    )
    repository_path = Path(parser.parse_args().repository).expanduser().resolve()

    if not repository_path.exists():
        raise FileNotFoundError(f"Repository not found: {repository_path}")
    if not repository_path.is_dir():
        raise NotADirectoryError(f"Not a directory: {repository_path}")

    return repository_path


def get_output_dir(repository_path: Path) -> Path:
    """Return the directory dedicated to one repository's artifacts."""
    output_dir = (Path("output") / repository_path.name).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def main() -> None:
    """Run the complete AI-Code-Summarizer pipeline."""
    configure_logging()

    repository_path = get_repository_path()
    output_dir = get_output_dir(repository_path)
    print_header()

    try:
        print_step("Scanning Repository...")
        scanner = RepositoryScanner(repository_path, output_dir)
        repository_data = scanner.scan()
        print_completed()

        print_step("Parsing AST...")
        parser = ASTParser(
            repository_path=repository_path,
            repository_structure=repository_data["structure"],
            output_dir=output_dir,
        )
        parser.parse()
        print_completed()

        print_step("Building Context...")
        context_builder = ContextBuilder(output_dir)
        context_builder.build()
        print_completed()

        print_step("Generating Gemini Summaries...")
        summarizer = GeminiSummarizer(output_dir)
        summarizer.summarize()
        print_completed()

        print("File summaries saved.")
        print()

        print_step("Generating Hierarchical Summaries...")
        hierarchical_summarizer = HierarchicalSummarizer(output_dir)
        hierarchical_summarizer.summarize()
        print_completed()

        print("Module and repository summaries saved.")
        print()

        print_step("Generating Documentation...")
        documentation_generator = DocumentationGenerator(output_dir)
        documentation_generator.generate()
        print_completed()

        print("Documentation saved.")
        print()
        print("====================================")
    except (ImportError, OSError, ValueError) as error:
        logger.exception("AI-Code-Summarizer pipeline failed: %s", error)
        raise


if __name__ == "__main__":
    main()
