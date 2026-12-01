#!/usr/bin/env python3
"""Command-line pipeline orchestrator for the research system.

Every stage delegates ALL research logic to the corresponding executed
notebook, which itself imports exclusively from ``src/`` - so no modeling
logic is duplicated here. The orchestrator's responsibilities are:

* explicit stage registry with artifact-based prerequisites;
* loud failures (non-zero exit, logged tracebacks) - never silent;
* centralized logging to ``outputs/logs/``;
* methodologically correct ordering for ``--stage all``.

Usage:

    python main.py --stage audit
    python main.py --stage preprocess
    python main.py --stage eda
    python main.py --stage decomposition
    python main.py --stage sarima
    python main.py --stage lstm
    python main.py --stage hybrid
    python main.py --stage evaluate
    python main.py --stage analytics
    python main.py --stage sensitivity
    python main.py --stage seed_robustness
    python main.py --stage all

Extra flags: ``--check-only`` (verify prerequisites without executing),
``--list-stages``, ``--timeout`` (seconds per notebook).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# Bootstrap only: make the project importable before src.config is available.
_BOOTSTRAP_ROOT = Path(__file__).resolve().parent
if str(_BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_ROOT))

from src.config import (  # noqa: E402
    AUDIT_OUTPUT_DIR,
    FIGURES_OUTPUT_DIR,
    HYBRID_MODEL_DIR,
    LSTM_MODEL_DIR,
    METRICS_OUTPUT_DIR,
    NOTEBOOKS_DIR,
    PREDICTIONS_OUTPUT_DIR,
    PROCESSED_WEEKLY_SERIES_PATH,
    PROCESSED_CLEANED_TRANSACTIONS_PATH,
    PROJECT_ROOT,
    RAW_DATASET_PATH,
    SARIMA_MODEL_DIR,
    TABLES_OUTPUT_DIR,
    get_logger,
)

logger = get_logger("cli_pipeline")

#: Hard ceiling for a single notebook execution (research fits can be slow).
DEFAULT_TIMEOUT_SECONDS = 5400


@dataclass(frozen=True)
class StageSpec:
    """One pipeline stage: its notebook, prerequisites, and key artifacts."""

    name: str
    notebook: str
    description: str
    #: Stages whose artifacts must exist before this stage may run.
    requires: tuple[str, ...] = field(default=())
    #: Representative artifacts proving this stage completed successfully.
    artifacts: tuple[Path, ...] = field(default=())

    @property
    def notebook_path(self) -> Path:
        return NOTEBOOKS_DIR / self.notebook


STAGES: dict[str, StageSpec] = {
    spec.name: spec
    for spec in (
        StageSpec(
            name="audit",
            notebook="01_audit_dataset.ipynb",
            description="Audit the raw OPAC workbook (read-only; Gate A evidence).",
            requires=(),
            artifacts=(AUDIT_OUTPUT_DIR / "dataset_summary.csv",),
        ),
        StageSpec(
            name="preprocess",
            notebook="02_preprocessing.ipynb",
            description="Locked cleaning rules + weekly series construction (Gate B).",
            requires=("audit",),
            artifacts=(
                PROCESSED_WEEKLY_SERIES_PATH,
                PROCESSED_CLEANED_TRANSACTIONS_PATH,
            ),
        ),
        StageSpec(
            name="eda",
            notebook="03_eda.ipynb",
            description="Exploratory analysis, extremes, structural-break scan.",
            requires=("preprocess",),
            artifacts=(FIGURES_OUTPUT_DIR / "weekly_time_series.png",),
        ),
        StageSpec(
            name="decomposition",
            notebook="04_mstl_decomposition.ipynb",
            description="ADF/KPSS diagnostics + MSTL seasonal-period selection.",
            requires=("preprocess",),
            artifacts=(FIGURES_OUTPUT_DIR / "mstl_decomposition.png",),
        ),
        StageSpec(
            name="sarima",
            notebook="05_sarima.ipynb",
            description="Candidate search + explicit SARIMAX fit (train only).",
            requires=("preprocess", "decomposition"),
            artifacts=(
                SARIMA_MODEL_DIR / "sarima_final.pkl",
                PREDICTIONS_OUTPUT_DIR / "sarima_predictions.csv",
            ),
        ),
        StageSpec(
            name="lstm",
            notebook="06_lstm.ipynb",
            description="Standalone LSTM search, refit, recursive forecast.",
            requires=("preprocess",),
            artifacts=(
                LSTM_MODEL_DIR / "lstm_final.keras",
                PREDICTIONS_OUTPUT_DIR / "lstm_predictions.csv",
            ),
        ),
        StageSpec(
            name="hybrid",
            notebook="07_hybrid_sarima_lstm.ipynb",
            description="Residual-based hybrid combining Stage 7 + Stage 8 outputs.",
            requires=("sarima", "lstm"),
            artifacts=(PREDICTIONS_OUTPUT_DIR / "hybrid_predictions.csv",),
        ),
        StageSpec(
            name="evaluate",
            notebook="08_evaluation.ipynb",
            description="Formal RMSE/MAE/MAPE comparison on the shared test set.",
            requires=("hybrid",),
            artifacts=(
                METRICS_OUTPUT_DIR / "metrics.json",
                TABLES_OUTPUT_DIR / "model_comparison.csv",
            ),
        ),
        StageSpec(
            name="analytics",
            notebook="09_consumer_analytics.ipynb",
            description="Consumer-analytics insights from validated forecasts.",
            requires=("evaluate",),
            artifacts=(TABLES_OUTPUT_DIR / "ca_projection_summary.csv",),
        ),
        StageSpec(
            name="sensitivity",
            notebook="10_sarima_sensitivity.ipynb",
            description=(
                "Reviewer #2: July 2023 spike, level shift, log1p, and "
                "partial-week SARIMA sensitivity; ACF(52) diagnostics."
            ),
            requires=("audit", "preprocess"),
            artifacts=(
                TABLES_OUTPUT_DIR / "sarima_sensitivity_summary.csv",
                TABLES_OUTPUT_DIR / "sarima_sensitivity_grid.csv",
                FIGURES_OUTPUT_DIR / "sarima_sensitivity_acf52.png",
            ),
        ),
        StageSpec(
            name="seed_robustness",
            notebook="11_seed_robustness.ipynb",
            description=(
                "Reviewer #3: ten-seed LSTM/residual-LSTM loop, including "
                "rolling-origin; mean ± SD RMSE/MAE."
            ),
            requires=("sarima", "lstm", "hybrid"),
            artifacts=(
                TABLES_OUTPUT_DIR / "seed_robustness_summary.csv",
                TABLES_OUTPUT_DIR / "seed_robustness_main_summary.csv",
                FIGURES_OUTPUT_DIR / "seed_robustness_summary.png",
            ),
        ),
    )
}

#: Methodological execution order for ``--stage all`` (AGENTS.md section 29).
PIPELINE_ORDER: tuple[str, ...] = (
    "audit", "preprocess", "eda", "decomposition",
    "sarima", "lstm", "hybrid", "evaluate", "analytics", "sensitivity",
    "seed_robustness",
)


def fail(message: str) -> None:
    """Log loudly and terminate with a non-zero exit status."""
    logger.error("%s", message)
    print(f"\n[PIPELINE ERROR] {message}", file=sys.stderr)
    raise SystemExit(1)


def check_raw_dataset() -> None:
    """Fail early when the immutable raw source is absent."""
    if not RAW_DATASET_PATH.exists():
        fail(
            f"Raw dataset missing at '{RAW_DATASET_PATH}'. "
            "Place the original file there; the pipeline never modifies it."
        )


def missing_artifacts(stage: StageSpec) -> list[tuple[str, Path]]:
    """Return ``(stage_name, path)`` pairs of unmet prerequisite artifacts."""
    missing: list[tuple[str, Path]] = []
    for required_stage in stage.requires:
        for artifact in STAGES[required_stage].artifacts:
            if not artifact.exists():
                missing.append((required_stage, artifact))
    return missing


def enforce_prerequisites(stage: StageSpec) -> None:
    """Abort with actionable guidance when prerequisite artifacts are absent."""
    missing = missing_artifacts(stage)
    if not missing:
        logger.info("Prerequisites for '%s': satisfied.", stage.name)
        return
    details = "\n".join(
        f"  - stage '{name}' -> missing artifact: {path}"
        for name, path in missing
    )
    suggested = sorted({name for name, _ in missing})
    fail(
        f"Stage '{stage.name}' cannot start because prerequisite artifacts are "
        f"missing:\n{details}\nRun first: "
        f"python main.py --stage {' && python main.py --stage '.join(suggested)}"
    )


def execute_stage(stage: StageSpec, timeout: int) -> None:
    """Execute the stage notebook via nbconvert and surface any cell error."""
    import nbformat

    if not stage.notebook_path.exists():
        fail(f"Notebook not found: '{stage.notebook_path}'.")
    check_raw_dataset()

    logger.info("=== STAGE '%s' | executing %s ===", stage.name, stage.notebook)
    started = time.monotonic()
    command = [
        sys.executable, "-m", "jupyter", "nbconvert",
        "--to", "notebook",
        "--execute",
        "--inplace",
        str(stage.notebook_path),
        f"--ExecutePreprocessor.timeout={timeout}",
    ]
    result = subprocess.run(
        command,
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )

    elapsed = time.monotonic() - started
    if result.returncode != 0:
        # Surface the tail of nbconvert output so the failing cell is visible.
        combined = (result.stderr or "") + (result.stdout or "")
        tail = "\n".join(combined.strip().splitlines()[-40:])
        logger.error("Stage '%s' FAILED after %.1fs.\n%s",
                     stage.name, elapsed, tail)
        fail(
            f"Notebook '{stage.notebook_path.name}' exited with code "
            f"{result.returncode}. See the traceback above and "
            f"'outputs/logs/pipeline.log'."
        )

    # Defensive post-check: an executed notebook must be error-free.
    notebook = nbformat.read(stage.notebook_path, as_version=4)
    error_outputs = [
        output.get("ename", "UnknownError")
        for cell in notebook.cells
        if cell.cell_type == "code"
        for output in cell.get("outputs", [])
        if output.get("output_type") == "error"
    ]
    if error_outputs:
        fail(f"Stage '{stage.name}' stored cell errors: {error_outputs}")

    produced = [str(a) for a in stage.artifacts if a.exists()]
    if len(produced) != len(stage.artifacts):
        still_missing = [str(a) for a in stage.artifacts if not a.exists()]
        fail(f"Stage '{stage.name}' finished but did not produce: {still_missing}")

    logger.info(
        "Stage '%s' completed in %.1fs; artifacts verified (%d).",
        stage.name, elapsed, len(produced),
    )


def run_stage_chain(stages: list[str], check_only: bool, timeout: int) -> None:
    """Run (or dry-check) an ordered list of stages with loud failures."""
    for name in stages:
        stage = STAGES[name]
        print(f"\n--- stage: {name} ---\n{stage.description}")
        enforce_prerequisites(stage)
        if check_only:
            print("prerequisites: OK (check-only, not executing)")
            continue
        execute_stage(stage, timeout)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Reproducible research pipeline. All logic lives in src/ and the "
            "executed notebooks; this CLI only orchestrates, verifies "
            "prerequisites, logs, and reports errors."
        ),
    )
    parser.add_argument(
        "--stage",
        default=None,
        choices=[*STAGES, "all"],
        help="pipeline stage to run ('all' runs every stage in methodological order)",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="verify prerequisite artifacts without executing anything",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"per-notebook execution ceiling in seconds (default {DEFAULT_TIMEOUT_SECONDS})",
    )
    parser.add_argument("--list-stages", action="store_true",
                        help="print the stage table and exit")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_stages:
        print(f"{'stage':<16}{'notebook':<34}requires")
        print("-" * 70)
        for name in PIPELINE_ORDER:
            stage = STAGES[name]
            print(f"{name:<16}{stage.notebook:<34}"
                  f"{', '.join(stage.requires) or '-'}")
        print(f"{'all':<16}{'-':<34}{', '.join(PIPELINE_ORDER)}")
        return

    if args.stage is None:
        parser.error("--stage is required unless --list-stages is given.")

    if args.stage == "all":
        logger.info("Running FULL pipeline in methodological order: %s",
                     " -> ".join(PIPELINE_ORDER))
        run_stage_chain(list(PIPELINE_ORDER), args.check_only, args.timeout)
    else:
        run_stage_chain([args.stage], args.check_only, args.timeout)

    logger.info("Requested work finished successfully.")


if __name__ == "__main__":
    main()
