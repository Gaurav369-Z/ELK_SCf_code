"""Parse a completed ELK run, verify delivered parameters, classify its outcome and determine the next campaign action."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .production_engine import parse_run
from .parameter_gates import evaluate_parameter_execution
from .scientific_classifier import (
    classify_execution,
    classify_pathologies,
)
from .decision_engine import decide_after_point


def postprocess_parameter_point(
    *,
    run_dir: Path,
    return_code: int,
    expected_ngridk,
    generated_ngridk,
    predicted_gkmax_inv_bohr: float,
    requested_gmaxvr_inv_bohr: float,
) -> dict[str, Any]:
    """
    Authoritatively post-process one completed ELK point.
    """

    run_dir = Path(run_dir)

    # Raw validated ELK parsing

    parsed = parse_run(
        run_dir,
        return_code,
    )

    actual_gkmax = parsed.get(
        "gkmax_inv_bohr_best_effort"
    )

    actual_gmaxvr = parsed.get(
        "gmaxvr_inv_bohr_best_effort"
    )

    # Parameter-delivery gates

    gates = evaluate_parameter_execution(
        expected_ngridk,
        generated_ngridk,
        predicted_gkmax_inv_bohr,
        actual_gkmax,
        requested_gmaxvr_inv_bohr,
        actual_gmaxvr,
    )

    # Scientific execution class

    classified = classify_execution(
        parsed,
        run_dir,
        return_code,
    )

    # Numerical pathology subclasses

    pathologies = classify_pathologies(
        run_dir
    )

    # Decision-engine input

    decision_row = {
        "parameter_execution_gate":
            gates["parameter_execution_gate"],

        "execution_class":
            classified["execution_class"],

        "failure_subclass":
            pathologies,

        "binary_target":
            classified["binary_target"],
    }

    decision = decide_after_point(
        decision_row
    )

    return {
        "run_dir":
            str(run_dir),

        "return_code":
            int(return_code),

        "parsed":
            parsed,

        "gates":
            gates,

        "classified":
            classified,

        "pathologies":
            pathologies,

        "decision":
            decision,
    }
