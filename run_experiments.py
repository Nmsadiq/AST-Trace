"""Run the five-part AST citation evaluation on public Python repositories."""

from __future__ import annotations

import csv
import json
import logging
import random
import subprocess
from pathlib import Path
from typing import Any

from ast_parser import ASTParser
from context_builder import ContextBuilder
from hierarchical_summarizer import HierarchicalSummarizer
from report_generator import DocumentationGenerator
from scanner import RepositoryScanner
from summarizer import GeminiSummarizer


PROJECT_ROOT = Path(__file__).resolve().parent
BENCHMARK_ROOT = PROJECT_ROOT / "benchmark_repos"
OUTPUT_ROOT = PROJECT_ROOT / "experiment_outputs"
REPOSITORIES = {
    "click": ("https://github.com/pallets/click.git", "src/click"),
    "requests": ("https://github.com/psf/requests.git", "src/requests"),
    "flask": ("https://github.com/pallets/flask.git", "src/flask"),
    "httpx": ("https://github.com/encode/httpx.git", "httpx"),
}
AUDIT_COLUMNS = [
    "repository", "hierarchy_level", "claim", "evidence_ids", "is_resolvable",
    "first_symbol_file", "first_symbol_lines", "first_symbol_docstring",
    "human_entailment_score_0_to_2", "human_notes",
]


def load_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def clone_repositories() -> dict[str, Path]:
    roots: dict[str, Path] = {}
    BENCHMARK_ROOT.mkdir(parents=True, exist_ok=True)
    for name, (url, target) in REPOSITORIES.items():
        checkout = BENCHMARK_ROOT / name
        if not checkout.exists():
            subprocess.run(["git", "clone", "--depth", "1", url, str(checkout)], check=True)
        source = checkout / target
        if not source.is_dir():
            raise FileNotFoundError(f"Expected source directory for {name}: {source}")
        roots[name] = source
    return roots


def run_repository(name: str, source_root: Path) -> Path:
    output_dir = OUTPUT_ROOT / name
    output_dir.mkdir(parents=True, exist_ok=True)
    scan = RepositoryScanner(source_root, output_dir).scan()
    ASTParser(source_root, scan["structure"], output_dir).parse()
    ContextBuilder(output_dir).build()
    GeminiSummarizer(output_dir, mode="raw").summarize()
    GeminiSummarizer(output_dir, mode="ast").summarize()
    HierarchicalSummarizer(output_dir).summarize()
    DocumentationGenerator(output_dir).generate()
    return output_dir


def summary_claims(data: Any) -> list[dict[str, Any]]:
    if not isinstance(data, dict):
        return []
    claims = data.get("claims", [])
    return [claim for claim in claims if isinstance(claim, dict)] if isinstance(claims, list) else []


def collect_claims(file_data: Any, module_data: Any, repo_data: Any, registry: dict[str, Any]) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    pools: dict[str, list[dict[str, Any]]] = {"file": [], "module": [], "repository": []}
    totals = {"claims": 0, "attached_claims": 0, "resolvable_claims": 0,
              "valid_citations": 0, "all_citations": 0, "preserved_claims": 0,
              "hierarchical_claims": 0}

    def add(level: str, repository: str, summary: Any, mode: str = "") -> None:
        if not isinstance(summary, dict):
            return
        claims = summary_claims(summary)
        for claim in claims:
            ids = claim.get("evidence_ids", [])
            ids = ids if isinstance(ids, list) else []
            valid_ids = [sid for sid in ids if isinstance(sid, str) and sid in registry]
            totals["claims"] += 1
            totals["attached_claims"] += bool(ids)
            totals["resolvable_claims"] += bool(ids) and len(valid_ids) == len(ids)
            totals["valid_citations"] += len(valid_ids)
            totals["all_citations"] += len(ids)
            if level != "file":
                totals["hierarchical_claims"] += 1
                preserved_ids = set(summary.get("preserved_from_child_ids", []))
                totals["preserved_claims"] += bool(ids) and all(
                    isinstance(sid, str) and sid in preserved_ids and sid in registry for sid in ids
                )
            pools[level].append({"repository": repository, "hierarchy_level": level + (f" ({mode})" if mode else ""),
                "claim": str(claim.get("claim", "")), "evidence_ids": ids,
                "is_resolvable": bool(ids) and len(valid_ids) == len(ids), "registry": registry})

    for mode, content in (("Raw", file_data.get("raw", {})), ("AST", file_data.get("ast", {}))):
        if isinstance(content, dict):
            for item in content.values():
                add("file", "", item, mode)
    if isinstance(module_data, dict):
        for item in module_data.values():
            add("module", "", item)
    add("repository", "", repo_data)
    return totals, pools


def symbol_fields(ids: list[Any], registry: dict[str, Any]) -> tuple[str, str, str]:
    for symbol_id in ids:
        record = registry.get(symbol_id) if isinstance(symbol_id, str) else None
        if isinstance(record, dict):
            start, end = record.get("start_line", ""), record.get("end_line", "")
            return str(record.get("file_path", "")), f"L{start}-L{end}", str(record.get("docstring") or "")
    return "", "", ""


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    roots = clone_repositories()
    results: dict[str, Any] = {"repositories": {}, "telemetry": {}}
    audit_rows: list[dict[str, Any]] = []
    audit_pools: dict[str, list[dict[str, Any]]] = {"file": [], "module": [], "repository": []}
    rng = random.Random(42)

    for name, source_root in roots.items():
        print(f"Starting experiment for {name}: {source_root}", flush=True)
        output_dir = run_repository(name, source_root)
        ast_data = load_json(output_dir / "ast_data.json", {})
        registry = load_json(output_dir / "symbol_registry.json", {})
        raw = load_json(output_dir / "file_summaries_raw_baseline.json", {})
        ast = load_json(output_dir / "file_summaries.json", {})
        modules = load_json(output_dir / "module_summaries.json", {})
        repository = load_json(output_dir / "repository_summary.json", {})
        totals, pools = collect_claims({"raw": raw, "ast": ast}, modules, repository, registry)
        for level, rows in pools.items():
            for row in rows:
                row["repository"] = name
                audit_pools[level].append(row)

        telemetry: dict[str, dict[str, float]] = {}
        for level, summaries in (("file_raw", raw), ("file_ast", ast), ("module", modules), ("repository", {"repo": repository})):
            prompt = output = latency = 0.0
            if isinstance(summaries, dict):
                for item in summaries.values():
                    if not isinstance(item, dict): continue
                    data = item.get("telemetry", {})
                    if isinstance(data, dict):
                        prompt += float(data.get("prompt_tokens", 0) or 0)
                        output += float(data.get("output_tokens", 0) or 0)
                        latency += float(data.get("latency_ms", 0) or 0)
            telemetry[level] = {"prompt_tokens": prompt, "output_tokens": output, "latency_ms": latency}
            bucket = results["telemetry"].setdefault(level, {"prompt_tokens": 0.0, "output_tokens": 0.0, "latency_ms": 0.0})
            for key, value in telemetry[level].items(): bucket[key] += value

        claims_total = totals["claims"]
        results["repositories"][name] = {
            "scale": {"python_files": int(ast_data.get("total_python_files_parsed", 0)),
                      "indexed_symbols": len(registry), "modules": len(modules) if isinstance(modules, dict) else 0},
            "citation_attachment_rate": totals["attached_claims"] / claims_total if claims_total else 0.0,
            "claim_resolvability_rate": totals["resolvable_claims"] / claims_total if claims_total else 0.0,
            "hierarchical_preservation_rate": totals["preserved_claims"] / totals["hierarchical_claims"] if totals["hierarchical_claims"] else 0.0,
            "citation_precision": totals["valid_citations"] / totals["all_citations"] if totals["all_citations"] else 0.0,
            "telemetry": telemetry,
        }
        print(f"Finished {name}: {results['repositories'][name]['scale']}", flush=True)


    for level in ("file", "module", "repository"):
        sample = audit_pools[level][:]
        rng.shuffle(sample)
        for row in sample[:12]:
            file_name, line_range, docstring = symbol_fields(row["evidence_ids"], row["registry"])
            audit_rows.append({"repository": row["repository"], "hierarchy_level": row["hierarchy_level"],
                "claim": row["claim"], "evidence_ids": json.dumps(row["evidence_ids"], ensure_ascii=False),
                "is_resolvable": row["is_resolvable"], "first_symbol_file": file_name,
                "first_symbol_lines": line_range, "first_symbol_docstring": docstring,
                "human_entailment_score_0_to_2": "", "human_notes": ""})

    (OUTPUT_ROOT / "experiment_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    with (OUTPUT_ROOT / "human_audit_sample.csv").open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=AUDIT_COLUMNS)
        writer.writeheader()
        writer.writerows(audit_rows)
    print(f"Wrote {OUTPUT_ROOT / 'experiment_results.json'} and {OUTPUT_ROOT / 'human_audit_sample.csv'}")


if __name__ == "__main__":
    main()
