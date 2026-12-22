#!/usr/bin/env python3

"""
Single-point ELK production workflow.

One structure:
    P0 structure preflight
    P1 RMT probe
    P2 numerical parameter design
    P3 ELK preparation + execution
    P4 parameter delivery gates
    P5 scientific classification
    P6 decision
    P7 authoritative dataset record
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pymatgen.core import Structure

from elk_production.rmt_probe import (
    load_frozen_f0,
    get_or_run_rmt_probe,
)

from elk_production.structure_preflight import (
    run_structure_preflight,
)

from elk_production.parameter_design import (
    build_parameter_point,
)

from elk_production.production_engine import (
    prepare_parameter_point,
    execute_prepared_point,
)

from elk_production.point_pipeline import (
    postprocess_parameter_point,
)

from elk_production.dataset_registry import (
    build_dataset_row,
    load_registry,
    add_row,
    write_registry,
)


ROOT = Path(
    "/path/to/ELK_PROJECT"
)

PROJECT = ROOT.parent

F0_CODE = (
    PROJECT
    / "releases"
    / "F0_VALIDATED_v0.1"
    / "elk_f0_updated.py"
)

ELK = Path(
    "/path/to/elk-11.0.2/src/elk"
)

SPECIES = Path(
    "/path/to/elk-11.0.2/species"
)

DATASET_ROOT = (
    ROOT
    / "elk_dataset"
)

THREADS = 32
TIMEOUT = 14400


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--structure",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--material-id",
        required=True,
    )

    parser.add_argument(
        "--kdist",
        required=True,
        type=float,
    )

    parser.add_argument(
        "--rgkmax",
        required=True,
        type=float,
    )

    parser.add_argument(
        "--eta",
        required=True,
        type=float,
    )

    parser.add_argument(
        "--formula",
        default=None,
    )

    args = parser.parse_args()

    structure_path = (
        args.structure.resolve()
    )

    material_id = args.material_id

    # Load frozen scientific engine

    f0 = load_frozen_f0(
        F0_CODE,
        ELK,
    )

    # P0 — structure preflight

    preflight = run_structure_preflight(
        f0=
            f0,

        structure_path=
            structure_path,

        expected_formula=
            args.formula,
    )

    if (
        preflight[
            "intrinsic_structure_gate"
        ]
        != "PASS"
    ):
        raise SystemExit(
            "FAIL: intrinsic structure preflight."
        )

    if (
        preflight[
            "external_consistency_gate"
        ]
        == "FAIL"
    ):
        raise SystemExit(
            "FAIL: supplied metadata inconsistent."
        )

    print(
        "P0 structure preflight = PASS"
    )

    # Dataset locations

    material_root = (
        DATASET_ROOT
        / "runs"
        / material_id
    )

    probe_root = (
        DATASET_ROOT
        / "rmt_probes"
        / material_id
    )

    csv_path = (
        DATASET_ROOT
        / "dataset.csv"
    )

    json_path = (
        DATASET_ROOT
        / "dataset.json"
    )

    # verify material identity before cache reuse.

    import hashlib

    source_sha = hashlib.sha256(
        structure_path.read_bytes()
    ).hexdigest()

    identity_path = (
        DATASET_ROOT / "material_identity" /
        f"{material_id}.json"
    )

    identity_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    registered = load_registry(json_path)

    previous_rows = [
        r for r in registered
        if r["material_id"] == material_id
    ]

    current_hash = preflight["structure_hash"]

    for previous in previous_rows:

        if previous["structure_hash"] != current_hash:

            raise SystemExit(
                "FAIL: material ID conflicts with "
                "existing standardized structure."
            )

    identity = {
        "material_id": material_id,
        "structure_hash": current_hash,
        "source_sha256": source_sha,
    }

    if identity_path.is_file():

        previous_identity = json.loads(
            identity_path.read_text()
        )

        if previous_identity != identity:

            raise SystemExit(
                "FAIL: material identity mismatch."
            )

    else:

        if probe_root.exists() and not previous_rows:

            raise SystemExit(
                "QUARANTINE: existing unregistered "
                "RMT probe requires provenance review."
            )

        if material_root.exists() and not previous_rows:

            raise SystemExit(
                "QUARANTINE: existing unregistered "
                "run directory requires review."
            )

        tmp = identity_path.with_suffix(".json.tmp")

        tmp.write_text(
            json.dumps(
                identity,
                indent=2,
                sort_keys=True,
            )
        )

        tmp.replace(identity_path)

    print("Material identity gate = PASS")

    # P1 — RMT probe

    probe = get_or_run_rmt_probe(
        structure_path=
            structure_path,

        species_dir=
            SPECIES,

        elk_binary=
            ELK,

        f0_code=
            F0_CODE,

        output_root=
            probe_root,

        omp_threads=
            THREADS,

        timeout_seconds=
            TIMEOUT,
    )

    if (
        probe[
            "rmt_extraction_gate"
        ]
        != "PASS"
    ):
        raise SystemExit(
            "FAIL: authoritative RMT extraction failed."
        )

    rmt_avg = float(
        probe["rmt_avg_bohr"]
    )

    print(
        "P1 RMT extraction = PASS"
    )

    print(
        "RMTavg =",
        rmt_avg,
    )

    # P2 — parameter design

    standardized = (
        Structure.from_file(
            str(
                structure_path
            )
        )
    )

    # Use the same standardized geometry through frozen F0
    _, primitive, _ = (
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

    point = build_parameter_point(
        reciprocal_lengths_invA=
            reciprocal_lengths,

        kdist_invA=
            args.kdist,

        rgkmax=
            args.rgkmax,

        eta_G=
            args.eta,

        rmt_avg_bohr=
            rmt_avg,
    )

    point_id = (
        f"{material_id}"
        f"__k{args.kdist:.6f}"
        f"__R{args.rgkmax:.6f}"
        f"__eta{args.eta:.6f}"
    )

    point[
        "point_id"
    ] = point_id

    print(
        "P2 parameter point =",
        point_id,
    )

    print(
        "ngridk =",
        point["ngridk"],
    )

    print(
        "gkmax =",
        point["gkmax_inv_bohr"],
    )

    print(
        "gmaxvr =",
        point["gmaxvr_inv_bohr"],
    )

    # Duplicate protection BEFORE execution

    rows = load_registry(
        json_path
    )

    existing_ids = {
        row["point_id"]
        for row in rows
    }

    if point_id in existing_ids:
        raise SystemExit(
            f"SKIP: authoritative point already exists: {point_id}"
        )

    # P3 — prepare + execute

    point_root = (
        material_root
        / (
            f"k{args.kdist:.6f}"
            f"_R{args.rgkmax:.6f}"
            f"_eta{args.eta:.6f}"
        )
    )

    if point_root.exists():

        raise SystemExit(
            f"QUARANTINE: uncommitted run directory: {point_root}. "
            "Existing evidence preserved; no automatic rerun."
        )

    prepared = prepare_parameter_point(
        f0=
            f0,

        structure_path=
            structure_path,

        species_dir=
            SPECIES,

        elk_binary=
            ELK,

        output_root=
            point_root,

        point=
            point,
    )

    executed = execute_prepared_point(
        f0=
            f0,

        run_dir=
            Path(
                prepared[
                    "run_dir"
                ]
            ),

        omp_threads=
            THREADS,

        timeout_seconds=
            TIMEOUT,
    )

    print(
        "P3 execution return code =",
        executed["return_code"],
    )

    # P4-P6 — gates/classification/decision

    processed = postprocess_parameter_point(
        run_dir=
            Path(
                prepared[
                    "run_dir"
                ]
            ),

        return_code=
            executed[
                "return_code"
            ],

        expected_ngridk=
            point["ngridk"],

        generated_ngridk=
            prepared[
                "generated_ngridk"
            ],

        predicted_gkmax_inv_bohr=
            point[
                "gkmax_inv_bohr"
            ],

        requested_gmaxvr_inv_bohr=
            point[
                "gmaxvr_inv_bohr"
            ],
    )

    print(
        "P4 parameter gate =",
        processed[
            "gates"
        ][
            "parameter_execution_gate"
        ],
    )

    print(
        "P5 execution class =",
        processed[
            "classified"
        ][
            "execution_class"
        ],
    )

    print(
        "P6 decision =",
        processed[
            "decision"
        ][
            "decision"
        ],
    )

    # P7 — dataset row

    primitive_elements = sorted(
        {
            site.specie.symbol
            for site in primitive
        }
    )

    row = build_dataset_row(
        material_id=
            material_id,

        formula=
            preflight[
                "standardized_reduced_formula"
            ],

        structure_hash=
            preflight[
                "structure_hash"
            ],

        prototype_family=
            None,

        spacegroup_number=
            preflight[
                "space_group_number"
            ],

        natoms=
            preflight[
                "standardized_natoms"
            ],

        elements=
            primitive_elements,

        rmt_avg_bohr=
            rmt_avg,

        kdist_invA=
            point[
                "kdist_invA"
            ],

        ngridk=
            point[
                "ngridk"
            ],

        rgkmax=
            point[
                "rgkmax"
            ],

        eta_G=
            point[
                "eta_G"
            ],

        gkmax_inv_bohr=
            point[
                "gkmax_inv_bohr"
            ],

        gmaxvr_inv_bohr=
            point[
                "gmaxvr_inv_bohr"
            ],

        gates=
            processed[
                "gates"
            ],

        parsed=
            processed[
                "parsed"
            ],

        classified=
            processed[
                "classified"
            ],

        pathologies=
            processed[
                "pathologies"
            ],

        run_dir=
            prepared[
                "run_dir"
            ],

        source_structure=
            str(
                structure_path
            ),
    )

    rows = add_row(
        rows,
        row,
    )

    write_registry(
        rows,
        csv_path,
        json_path,
    )

    print()
    print("=" * 88)
    print("PRODUCTION POINT COMPLETE")
    print("=" * 88)

    print(
        "point_id =",
        point_id,
    )

    print(
        "execution_class =",
        row[
            "execution_class"
        ],
    )

    print(
        "binary_target =",
        row[
            "binary_target"
        ],
    )

    print(
        "energy_valid =",
        row[
            "energy_valid"
        ],
    )

    print(
        "decision =",
        processed[
            "decision"
        ][
            "decision"
        ],
    )

    print(
        "dataset =",
        json_path,
    )


if __name__ == "__main__":
    main()
