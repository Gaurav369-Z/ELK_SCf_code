"""
Production structure preflight for ELK numerical-dataset generation.

Mandatory acceptance is based only on intrinsic structure validity and
the frozen F0 standardization behavior.

External metadata checks are optional consistency checks only.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any


SYMPREC_ANGSTROM = 0.01
ANGLE_TOLERANCE_DEG = 5.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def run_structure_preflight(
    *,
    f0,
    structure_path: Path,
    expected_formula: str | None = None,
    expected_spacegroup: int | None = None,
    expected_primitive_natoms: int | None = None,
    expected_source_sha256: str | None = None,
) -> dict[str, Any]:
    """
    Validate and standardize one candidate production structure.

    Mandatory intrinsic gate:
      - frozen F0 validation succeeds
      - original + primitive remain ordered
      - reduced formula preserved
      - primitive volume finite and positive
      - raw/primitive site multiplicity agrees with volume multiplicity

    Optional external consistency checks:
      - expected formula
      - expected space group
      - expected primitive atom count
      - expected source SHA256

    Optional checks do not exist unless corresponding metadata is supplied.
    """

    structure_path = Path(
        structure_path
    ).resolve()

    source_sha256 = sha256_file(
        structure_path
    )

    original, primitive, symmetry = (
        f0.validate_and_standardize_structure(
            structure_path,
            SYMPREC_ANGSTROM,
            ANGLE_TOLERANCE_DEG,
        )
    )

    structure_hash = f0.structure_hash(
        primitive
    )

    original_formula = (
        original.composition.reduced_formula
    )

    primitive_formula = (
        primitive.composition.reduced_formula
    )

    ordered_pass = bool(
        original.is_ordered
        and primitive.is_ordered
    )

    formula_preservation_pass = (
        original_formula
        == primitive_formula
    )

    positive_volume_pass = (
        math.isfinite(
            primitive.volume
        )
        and primitive.volume > 0.0
    )

    site_multiplicity = (
        len(original)
        / len(primitive)
    )

    volume_multiplicity = (
        original.volume
        / primitive.volume
    )

    multiplicity_difference = abs(
        volume_multiplicity
        - site_multiplicity
    )

    volume_consistency_pass = (
        multiplicity_difference
        <= 1.0e-6
        * max(
            1.0,
            abs(site_multiplicity),
        )
    )

    intrinsic_checks = {
        "ordered_pass":
            ordered_pass,

        "formula_preservation_pass":
            formula_preservation_pass,

        "positive_volume_pass":
            positive_volume_pass,

        "volume_consistency_pass":
            volume_consistency_pass,
    }

    intrinsic_structure_gate = (
        "PASS"
        if all(
            intrinsic_checks.values()
        )
        else "FAIL"
    )

    external_checks = {}

    if expected_formula is not None:
        external_checks[
            "expected_formula_pass"
        ] = (
            primitive_formula
            == expected_formula
        )

    if expected_spacegroup is not None:
        external_checks[
            "expected_spacegroup_pass"
        ] = (
            int(
                symmetry[
                    "space_group_number"
                ]
            )
            == int(
                expected_spacegroup
            )
        )

    if expected_primitive_natoms is not None:
        external_checks[
            "expected_primitive_natoms_pass"
        ] = (
            len(primitive)
            == int(
                expected_primitive_natoms
            )
        )

    if expected_source_sha256 is not None:
        external_checks[
            "expected_source_sha256_pass"
        ] = (
            source_sha256
            == expected_source_sha256
        )

    external_consistency_gate = (
        "NOT_REQUESTED"
        if not external_checks
        else (
            "PASS"
            if all(
                external_checks.values()
            )
            else "FAIL"
        )
    )

    return {
        "structure_path":
            str(structure_path),

        "source_sha256":
            source_sha256,

        "structure_hash":
            structure_hash,

        "original_reduced_formula":
            original_formula,

        "standardized_reduced_formula":
            primitive_formula,

        "original_natoms":
            len(original),

        "standardized_natoms":
            len(primitive),

        "original_volume_A3":
            float(original.volume),

        "standardized_volume_A3":
            float(primitive.volume),

        "site_multiplicity":
            float(site_multiplicity),

        "volume_multiplicity":
            float(volume_multiplicity),

        "multiplicity_difference":
            float(
                multiplicity_difference
            ),

        "space_group_number":
            int(
                symmetry[
                    "space_group_number"
                ]
            ),

        "space_group_symbol":
            symmetry[
                "space_group_symbol"
            ],

        "crystal_system":
            symmetry[
                "crystal_system"
            ],

        "lattice_type":
            symmetry[
                "lattice_type"
            ],

        "point_group_symbol":
            symmetry[
                "point_group_symbol"
            ],

        "symprec_A":
            SYMPREC_ANGSTROM,

        "angle_tolerance_deg":
            ANGLE_TOLERANCE_DEG,

        **intrinsic_checks,

        "intrinsic_structure_gate":
            intrinsic_structure_gate,

        "external_checks":
            external_checks,

        "external_consistency_gate":
            external_consistency_gate,

        "domain_note":
            (
                "Frozen F0 validation does not prove genuine 3D bulk "
                "character. Slabs/vacuum structures must be excluded "
                "during dataset curation."
            ),
    }
