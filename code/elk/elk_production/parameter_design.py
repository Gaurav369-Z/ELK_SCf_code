"""Construct the numerical parameter settings for the ELK campaign."""

from __future__ import annotations

import math
from typing import Iterable, Sequence, Tuple


EPSLAT_DEFAULT = 1.0e-6


def build_kmesh(
    reciprocal_lengths_invA: Sequence[float],
    kdist_invA: float,
) -> Tuple[int, int, int]:
    """
    Construct the Gamma-centered ELK k-mesh.

    Rule validated in the F1/F2 workflow:

        N_i = ceil(|b_i| / kdist)

    reciprocal_lengths_invA must be reciprocal-vector magnitudes
    using the 2*pi convention, in inverse Angstrom.
    """
    if len(reciprocal_lengths_invA) != 3:
        raise ValueError(
            "Expected exactly 3 reciprocal-vector magnitudes"
        )

    if kdist_invA <= 0.0:
        raise ValueError("kdist_invA must be positive")

    mesh = []

    for b in reciprocal_lengths_invA:
        b = float(b)

        if not math.isfinite(b) or b <= 0.0:
            raise ValueError(
                f"Invalid reciprocal-vector magnitude: {b}"
            )

        mesh.append(
            int(math.ceil(b / float(kdist_invA)))
        )

    return tuple(mesh)


def calculate_gkmax(
    rgkmax: float,
    rmt_avg_bohr: float,
) -> float:
    """
    ELK isgkmax = -1 relation:

        gkmax = RGKMAX / RMT_avg
    """
    rgkmax = float(rgkmax)
    rmt_avg_bohr = float(rmt_avg_bohr)

    if rgkmax <= 0.0:
        raise ValueError("rgkmax must be positive")

    if rmt_avg_bohr <= 0.0:
        raise ValueError("rmt_avg_bohr must be positive")

    return rgkmax / rmt_avg_bohr


def calculate_gmaxvr(
    gkmax_inv_bohr: float,
    eta_G: float,
    epslat: float = EPSLAT_DEFAULT,
) -> float:
    """
    Validated F1/F2 gmaxvr construction:

        floor     = 2*gkmax + epslat
        requested = eta_G * 2*gkmax
        gmaxvr    = max(requested, floor)
    """
    gkmax = float(gkmax_inv_bohr)
    eta = float(eta_G)
    epslat = float(epslat)

    if gkmax <= 0.0:
        raise ValueError("gkmax_inv_bohr must be positive")

    if eta <= 0.0:
        raise ValueError("eta_G must be positive")

    if epslat < 0.0:
        raise ValueError("epslat must be non-negative")

    floor = 2.0 * gkmax + epslat
    requested = eta * 2.0 * gkmax

    return max(requested, floor)


def build_parameter_point(
    reciprocal_lengths_invA: Sequence[float],
    kdist_invA: float,
    rgkmax: float,
    eta_G: float,
    rmt_avg_bohr: float,
    epslat: float = EPSLAT_DEFAULT,
) -> dict:
    """
    Build one authoritative numerical parameter point.
    """
    ngridk = build_kmesh(
        reciprocal_lengths_invA,
        kdist_invA,
    )

    gkmax = calculate_gkmax(
        rgkmax,
        rmt_avg_bohr,
    )

    gmaxvr = calculate_gmaxvr(
        gkmax,
        eta_G,
        epslat,
    )

    return {
        "kdist_invA": float(kdist_invA),
        "ngridk": list(ngridk),
        "rgkmax": float(rgkmax),
        "eta_G": float(eta_G),
        "rmt_avg_bohr": float(rmt_avg_bohr),
        "gkmax_inv_bohr": gkmax,
        "gmaxvr_inv_bohr": gmaxvr,
        "epslat": float(epslat),
    }
