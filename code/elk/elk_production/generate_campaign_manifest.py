"""Construct the 15-point parameter manifest from the campaign policy, standardized structure and muffin-tin radius."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pymatgen.core import Structure

from .parameter_design import (
    build_parameter_point,
)


def generate_material_campaign(
    *,
    f0,
    structure_path: Path,
    material_id: str,
    rmt_avg_bohr: float,
    campaign_policy_path: Path,
) -> dict[str, Any]:

    structure_path = Path(
        structure_path
    ).resolve()

    campaign_policy_path = Path(
        campaign_policy_path
    ).resolve()

    policy = json.loads(
        campaign_policy_path.read_text()
    )

    if (
        policy["protocol"]
        != "ELK_PRODUCTION_PARAMETER_CAMPAIGN_V1"
    ):
        raise RuntimeError(
            "Unexpected campaign protocol."
        )

    # Exact standardized primitive used by frozen F0

    _, primitive, symmetry = (
        f0.validate_and_standardize_structure(
            structure_path,
            0.01,
            5.0,
        )
    )

    reciprocal_lengths = [
        float(x)
        for x in (
            primitive.lattice
            .reciprocal_lattice
            .lengths
        )
    ]

    structure_hash = (
        f0.structure_hash(
            primitive
        )
    )

    # Generate all frozen campaign points

    records = []

    for campaign_order, values in enumerate(
        policy["design"]["points"],
        start=1,
    ):

        kdist, rgkmax, eta_G = [
            float(x)
            for x in values
        ]

        point = build_parameter_point(
            reciprocal_lengths_invA=
                reciprocal_lengths,

            kdist_invA=
                kdist,

            rgkmax=
                rgkmax,

            eta_G=
                eta_G,

            rmt_avg_bohr=
                rmt_avg_bohr,
        )

        point_id = (
            f"{material_id}"
            f"__k{kdist:.6f}"
            f"__R{rgkmax:.6f}"
            f"__eta{eta_G:.6f}"
        )

        record = {
            "campaign_order":
                campaign_order,

            "point_id":
                point_id,

            "material_id":
                material_id,

            "structure_hash":
                structure_hash,

            "formula":
                primitive.composition.reduced_formula,

            "spacegroup_number":
                int(
                    symmetry[
                        "space_group_number"
                    ]
                ),

            "natoms":
                len(primitive),

            "kdist_invA":
                point[
                    "kdist_invA"
                ],

            "ngridk":
                point[
                    "ngridk"
                ],

            "rgkmax":
                point[
                    "rgkmax"
                ],

            "eta_G":
                point[
                    "eta_G"
                ],

            "rmt_avg_bohr":
                point[
                    "rmt_avg_bohr"
                ],

            "gkmax_inv_bohr":
                point[
                    "gkmax_inv_bohr"
                ],

            "gmaxvr_inv_bohr":
                point[
                    "gmaxvr_inv_bohr"
                ],

            "epslat":
                point[
                    "epslat"
                ],

            "campaign_role":
                (
                    "CENTER"
                    if (
                        kdist == 0.12
                        and rgkmax == 8.0
                        and eta_G == 1.2
                    )
                    else "DESIGN_POINT"
                ),

            "execution_status":
                "NOT_RUN",
        }

        records.append(
            record
        )

    # Hard manifest checks

    if len(records) != 15:
        raise RuntimeError(
            f"Expected 15 campaign points; "
            f"generated {len(records)}."
        )

    point_ids = [
        x["point_id"]
        for x in records
    ]

    if len(set(point_ids)) != 15:
        raise RuntimeError(
            "Duplicate campaign point IDs."
        )

    parameter_tuples = [
        (
            x["kdist_invA"],
            x["rgkmax"],
            x["eta_G"],
        )
        for x in records
    ]

    if len(set(parameter_tuples)) != 15:
        raise RuntimeError(
            "Duplicate parameter combinations."
        )

    return {
        "protocol":
            policy["protocol"],

        "material_id":
            material_id,

        "structure_path":
            str(structure_path),

        "structure_hash":
            structure_hash,

        "formula":
            primitive.composition.reduced_formula,

        "spacegroup_number":
            int(
                symmetry[
                    "space_group_number"
                ]
            ),

        "natoms":
            len(primitive),

        "rmt_avg_bohr":
            float(rmt_avg_bohr),

        "reciprocal_lengths_invA":
            reciprocal_lengths,

        "n_points":
            len(records),

        "points":
            records,
    }


def write_material_campaign(
    campaign: dict[str, Any],
    output_path: Path,
) -> None:

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if output_path.exists():
        raise RuntimeError(
            f"Campaign manifest exists: {output_path}"
        )

    output_path.write_text(
        json.dumps(
            campaign,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
