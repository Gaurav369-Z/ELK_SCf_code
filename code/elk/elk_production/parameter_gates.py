"""Check that delivered numerical parameters match requested settings. Numerical tolerance: 2e-6."""

from __future__ import annotations

from typing import Sequence


PARAMETER_TOLERANCE = 2.0e-6


def check_kmesh_gate(
    requested: Sequence[int],
    actual: Sequence[int],
) -> str:
    """
    Exact integer equality is required for the ELK k-mesh.
    """
    if len(requested) != 3 or len(actual) != 3:
        return "FAIL"

    req = tuple(int(x) for x in requested)
    act = tuple(int(x) for x in actual)

    return "PASS" if req == act else "FAIL"


def check_scalar_gate(
    requested: float,
    actual: float,
    tolerance: float = PARAMETER_TOLERANCE,
) -> str:
    """
    Absolute-tolerance gate for gkmax and gmaxvr.
    """
    requested = float(requested)
    actual = float(actual)
    tolerance = float(tolerance)

    if tolerance < 0.0:
        raise ValueError("tolerance must be non-negative")

    delta = abs(actual - requested)

    return "PASS" if delta <= tolerance else "FAIL"


def check_gkmax_gate(
    requested: float,
    actual: float,
) -> str:
    return check_scalar_gate(
        requested,
        actual,
        PARAMETER_TOLERANCE,
    )


def check_gmaxvr_gate(
    requested: float,
    actual: float,
) -> str:
    return check_scalar_gate(
        requested,
        actual,
        PARAMETER_TOLERANCE,
    )


def evaluate_parameter_execution(
    requested_kmesh,
    actual_kmesh,
    requested_gkmax,
    actual_gkmax,
    requested_gmaxvr,
    actual_gmaxvr,
) -> dict:
    """
    Return the three individual gates and combined parameter gate.
    """

    kmesh_gate = check_kmesh_gate(
        requested_kmesh,
        actual_kmesh,
    )

    gkmax_gate = check_gkmax_gate(
        requested_gkmax,
        actual_gkmax,
    )

    gmaxvr_gate = check_gmaxvr_gate(
        requested_gmaxvr,
        actual_gmaxvr,
    )

    combined = (
        "PASS"
        if (
            kmesh_gate == "PASS"
            and gkmax_gate == "PASS"
            and gmaxvr_gate == "PASS"
        )
        else "FAIL"
    )

    return {
        "kmesh_gate": kmesh_gate,
        "gkmax_gate": gkmax_gate,
        "gmaxvr_gate": gmaxvr_gate,
        "parameter_execution_gate": combined,
        "tolerance": PARAMETER_TOLERANCE,
    }
