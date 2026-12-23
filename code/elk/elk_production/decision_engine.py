"""Classify the next campaign action from the completed point. Numerical parameters are selected separately."""

from __future__ import annotations

from typing import Any


HIGH_R_PATHOLOGIES = {
    "LINEARISATION_ENERGY_FAILURE",
    "RDIRAC_FAILURE",
    "LOCAL_ORBITAL_DEGENERACY",
    "CHARGE_NORMALIZATION_FAILURE",
    "SEGFAULT",
    "SCF_DIVERGENCE_INDICATOR",
}


def decide_after_point(
    row: dict[str, Any],
    *,
    already_completed: bool = False,
) -> dict[str, Any]:

    if already_completed:
        return {
            "decision": "SKIP_ALREADY_COMPLETED",
            "continue_branch": False,
            "reason": (
                "Authoritative point already exists; "
                "rerun is not scientifically justified."
            ),
        }

    # Parameter delivery must be valid first.

    if row["parameter_execution_gate"] != "PASS":
        return {
            "decision": "INVALID_STOP",
            "continue_branch": False,
            "reason": (
                "Requested numerical parameters were not "
                "authoritatively reproduced by ELK."
            ),
        }

    if (
        "binary_target" in row
        and row["binary_target"] is None
    ):

        return {
            "decision": "INVALID_STOP",
            "continue_branch": False,
            "reason": (
                "Censored outcome without an authoritative "
                "scientific binary label."
            ),
        }

    execution_class = row["execution_class"]

    pathologies = set(
        row.get("failure_subclass", [])
    )

    # Successful SCF point

    if execution_class == "SCF_SUCCESS":
        return {
            "decision": "ACCEPT_AND_CONTINUE",
            "continue_branch": True,
            "reason": (
                "Scientifically valid SCF point obtained. "
                "A campaign-specific next point may be evaluated "
                "if it changes a scientific decision."
            ),
        }

    # Reproducible high-basis pathology

    detected_high_R_pathology = sorted(
        pathologies.intersection(
            HIGH_R_PATHOLOGIES
        )
    )

    if detected_high_R_pathology:
        return {
            "decision": "ACCEPT_AND_STOP_BRANCH",
            "continue_branch": False,
            "reason": (
                "Scientific numerical pathology detected; "
                "blind continuation to tighter parameters is prohibited."
            ),
            "stop_pathologies":
                detected_high_R_pathology,
        }

    # SCF maximum without explicit pathology tags

    if execution_class == "FAILED_SCF_MAX":
        return {
            "decision": "ACCEPT_AND_STOP_BRANCH",
            "continue_branch": False,
            "reason": (
                "SCF maximum reached. Failure is retained as a "
                "scientific dataset label; automatic tighter-parameter "
                "continuation is not justified."
            ),
        }

    # Process failure without scientific diagnosis

    if execution_class == "FAILED_PROCESS":
        return {
            "decision": "INVALID_STOP",
            "continue_branch": False,
            "reason": (
                "Process failure occurred without a classified "
                "scientific pathology. Requires forensic diagnosis "
                "before any rerun or continuation."
            ),
        }

    # Other ambiguous/non-success outcome

    return {
        "decision": "ACCEPT_AND_STOP_BRANCH",
        "continue_branch": False,
        "reason": (
            "Non-success outcome retained, but automatic continuation "
            "is not scientifically justified."
        ),
    }
