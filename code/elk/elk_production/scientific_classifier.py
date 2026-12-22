"""Classify scientific SCF outcomes from the operational parser evidence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


SUCCESS_RAW_STATUSES = {
    "SUCCESS_CLEAN",
    "SUCCESS_WITH_WARNINGS",
}


def classify_execution(
    parsed: dict[str, Any],
    run_dir: Path,
    return_code: int | None,
) -> dict[str, Any]:
    """
    Convert raw ELK operational evidence into the validated F2
    scientific execution class.

    Canonical classes:
        SCF_SUCCESS
        FAILED_SCF_MAX
        FAILED_PROCESS
        OTHER_NON_SUCCESS
    """

    run_dir = Path(run_dir)

    info_path = run_dir / "INFO.OUT"

    info_text = (
        info_path.read_text(errors="replace")
        if info_path.is_file()
        else ""
    )

    raw_status = parsed.get("status")

    rc = return_code

    convergence_marker = (
        "Convergence targets achieved"
        in info_text
    )

    max_scf_marker = (
        "Reached self-consistent loops maximum"
        in info_text
    )

    if (
        rc == 0
        and raw_status in SUCCESS_RAW_STATUSES
        and convergence_marker
    ):
        execution_class = "SCF_SUCCESS"

    elif max_scf_marker:
        execution_class = "FAILED_SCF_MAX"

    elif rc is not None and rc != 0:
        execution_class = "FAILED_PROCESS"

    else:
        execution_class = "OTHER_NON_SUCCESS"

    # Distinguish scientifically observed SCF outcomes
    # from runtime-censored process failures.
    #
    # A timeout means ELK did not reach an authoritative
    # SCF success/failure endpoint. It must therefore NOT
    # become a binary scientific label.

    timed_out = False

    metadata_path = run_dir / "metadata.json"

    if metadata_path.is_file():
        try:
            metadata = json.loads(
                metadata_path.read_text()
            )

            timed_out = bool(
                metadata
                .get("execution", {})
                .get("timed_out", False)
            )

        except Exception:
            pass

    # Standard timeout exit code used by the wrapper.
    if rc == 124:
        timed_out = True

    # conservative scientific-label policy

    if timed_out:

        binary_label = None
        binary_target = None

    elif execution_class == "SCF_SUCCESS" and rc == 0:

        binary_label = "SCF_SUCCESS"
        binary_target = 1

    elif (
        execution_class == "FAILED_SCF_MAX"
        and max_scf_marker
        and rc == 0
    ):

        binary_label = "SCF_FAILURE"
        binary_target = 0

    else:

        binary_label = None
        binary_target = None

    return {
        "raw_status":
            raw_status,

        "return_code":
            rc,

        "convergence_marker":
            convergence_marker,

        "max_scf_marker":
            max_scf_marker,

        "execution_class":
            execution_class,

        "timed_out":
            timed_out,

        "scientific_label":
            binary_label,

        "binary_target":
            binary_target,
    }


def classify_pathologies(
    run_dir: Path,
) -> list[str]:
    """
    Detect validated ELK numerical-pathology signatures.

    These are diagnostic subclasses only.
    They do not replace the canonical execution_class.
    """

    run_dir = Path(run_dir)

    chunks = []

    for name in (
        "stdout.log",
        "stderr.log",
        "INFO.OUT",
    ):
        p = run_dir / name

        if p.is_file():
            chunks.append(
                p.read_text(
                    errors="replace"
                ).lower()
            )

    text = "\n".join(chunks)

    tags = []

    if (
        "warning(rdirac): maximum iterations exceeded"
        in text
    ):
        tags.append(
            "RDIRAC_FAILURE"
        )

    if "warning(linengy)" in text:
        tags.append(
            "LINEARISATION_ENERGY_FAILURE"
        )

    if (
        "degenerate local-orbital radial functions"
        in text
    ):
        tags.append(
            "LOCAL_ORBITAL_DEGENERACY"
        )

    if "not enough empty states" in text:
        tags.append(
            "INSUFFICIENT_EMPTY_STATES_WARNING"
        )

    if "warning(rhonorm)" in text:
        tags.append(
            "CHARGE_NORMALIZATION_FAILURE"
        )

    if (
        "segmentation" in text
        or "sigsegv" in text
    ):
        tags.append(
            "SEGFAULT"
        )

    if (
        "total charge density incorrect"
        in text
    ):
        tags.append(
            "SCF_DIVERGENCE_INDICATOR"
        )

    return sorted(
        set(tags)
    )
