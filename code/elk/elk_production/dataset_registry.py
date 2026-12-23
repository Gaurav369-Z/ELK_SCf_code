"""Validate, deduplicate and store one record per material and numerical configuration."""

from __future__ import annotations

import csv
import json
import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any


WORKFLOW_VERSION = "ELK_PRODUCTION_DATASET_WORKFLOW_V1"


DATASET_FIELDS = [
    "point_id",
    "material_id",
    "formula",
    "structure_hash",
    "prototype_family",
    "spacegroup_number",
    "natoms",
    "elements",

    "rmt_avg_bohr",

    "kdist_invA",
    "ngridk",
    "rgkmax",
    "eta_G",
    "gkmax_inv_bohr",
    "gmaxvr_inv_bohr",

    "kmesh_gate",
    "gkmax_gate",
    "gmaxvr_gate",
    "parameter_execution_gate",

    "raw_status",
    "execution_class",
    "scientific_label",
    "binary_target",

    "failure_subclass",

    "energy_hartree",
    "energy_valid",

    "scf_loops",
    "last_scf_energy_change_hartree",

    "run_dir",
    "source_structure",
    "workflow_version",
]


def make_point_id(
    material_id: str,
    kdist_invA: float,
    rgkmax: float,
    eta_G: float,
) -> str:
    """
    Deterministic unique ID for one material/parameter point.
    """
    return (
        f"{material_id}"
        f"__k{float(kdist_invA):.6f}"
        f"__R{float(rgkmax):.6f}"
        f"__eta{float(eta_G):.6f}"
    )


def build_dataset_row(
    *,
    material_id: str,
    formula: str,
    structure_hash: str,
    prototype_family: str | None,
    spacegroup_number: int | None,
    natoms: int,
    elements,
    rmt_avg_bohr: float,
    kdist_invA: float,
    ngridk,
    rgkmax: float,
    eta_G: float,
    gkmax_inv_bohr: float,
    gmaxvr_inv_bohr: float,
    gates: dict[str, Any],
    parsed: dict[str, Any],
    classified: dict[str, Any],
    pathologies: list[str],
    run_dir: str,
    source_structure: str,
) -> dict[str, Any]:

    point_id = make_point_id(
        material_id,
        kdist_invA,
        rgkmax,
        eta_G,
    )

    execution_class = classified["execution_class"]

    parameter_pass = (
        gates["parameter_execution_gate"] == "PASS"
    )

    energy_valid = (
        execution_class == "SCF_SUCCESS"
        and classified["binary_target"] == 1
        and parameter_pass
        and parsed.get(
            "total_energy_hartree_per_cell"
        ) is not None
    )

    energy = (
        parsed.get(
            "total_energy_hartree_per_cell"
        )
        if energy_valid
        else None
    )

    return {
        "point_id":
            point_id,

        "material_id":
            material_id,

        "formula":
            formula,

        "structure_hash":
            structure_hash,

        "prototype_family":
            prototype_family,

        "spacegroup_number":
            spacegroup_number,

        "natoms":
            int(natoms),

        "elements":
            list(elements),

        "rmt_avg_bohr":
            float(rmt_avg_bohr),

        "kdist_invA":
            float(kdist_invA),

        "ngridk":
            [int(x) for x in ngridk],

        "rgkmax":
            float(rgkmax),

        "eta_G":
            float(eta_G),

        "gkmax_inv_bohr":
            float(gkmax_inv_bohr),

        "gmaxvr_inv_bohr":
            float(gmaxvr_inv_bohr),

        "kmesh_gate":
            gates["kmesh_gate"],

        "gkmax_gate":
            gates["gkmax_gate"],

        "gmaxvr_gate":
            gates["gmaxvr_gate"],

        "parameter_execution_gate":
            gates["parameter_execution_gate"],

        "raw_status":
            classified["raw_status"],

        "execution_class":
            execution_class,

        "scientific_label":
            classified["scientific_label"]
            if parameter_pass else None,

        "binary_target":
            classified["binary_target"]
            if parameter_pass else None,

        "failure_subclass":
            sorted(
                set(pathologies)
                | (
                    {"TIMEOUT"}
                    if classified.get(
                        "timed_out",
                        False,
                    )
                    else set()
                )
            ),

        "energy_hartree":
            energy,

        "energy_valid":
            bool(energy_valid),

        "scf_loops":
            parsed.get(
                "n_scf_loops_best_effort"
            ),

        "last_scf_energy_change_hartree":
            parsed.get(
                "last_scf_energy_change_hartree"
            ),

        "run_dir":
            str(run_dir),

        "source_structure":
            str(source_structure),

        "workflow_version":
            WORKFLOW_VERSION,
    }


def validate_row(
    row: dict[str, Any],
) -> None:

    missing = [
        x
        for x in DATASET_FIELDS
        if x not in row
    ]

    if missing:
        raise ValueError(
            f"Dataset row missing fields: {missing}"
        )

    target = row["binary_target"]
    label = row["scientific_label"]
    cls = row["execution_class"]
    gate = row["parameter_execution_gate"]
    tags = set(row.get("failure_subclass", []))

    if gate != "PASS" or "TIMEOUT" in tags:

        if target is not None or label is not None:
            raise ValueError(
                "Invalid or timeout point cannot have "
                "a scientific binary label."
            )

    elif target is None:

        if label is not None:
            raise ValueError(
                "Censored target requires null label."
            )

    elif type(target) is not int:

        raise ValueError("Invalid binary target type.")

    elif target == 1:

        if cls != "SCF_SUCCESS" or label != "SCF_SUCCESS":
            raise ValueError(
                "Invalid positive scientific label."
            )

    elif target == 0:

        if cls != "FAILED_SCF_MAX" or label != "SCF_FAILURE":
            raise ValueError(
                "Invalid negative scientific label."
            )

    else:

        raise ValueError("Invalid binary target.")

    if target != 1:

        if row["energy_valid"]:
            raise ValueError(
                "Non-positive point cannot have valid energy."
            )

        if row["energy_hartree"] is not None:
            raise ValueError(
                "Non-positive point cannot retain a "
                "scientific energy label."
            )

    if row["energy_valid"]:
        if row["energy_hartree"] is None:
            raise ValueError(
                "energy_valid=True but energy is None"
            )

        if (
            row["execution_class"]
            != "SCF_SUCCESS"
        ):
            raise ValueError(
                "Only SCF_SUCCESS may have valid energy"
            )

        if (
            row["parameter_execution_gate"]
            != "PASS"
        ):
            raise ValueError(
                "Valid energy requires parameter gate PASS"
            )

    else:
        if row["energy_hartree"] is not None:
            raise ValueError(
                "Invalid energy must be stored as None"
            )


def load_registry(
    json_path: Path,
) -> list[dict[str, Any]]:

    json_path = Path(json_path)

    if not json_path.is_file():
        return []

    data = json.loads(
        json_path.read_text()
    )

    if not isinstance(data, list):
        raise ValueError(
            "Registry JSON must contain a list"
        )

    return data


def add_row(
    rows: list[dict[str, Any]],
    row: dict[str, Any],
) -> list[dict[str, Any]]:

    validate_row(row)

    existing = {
        x["point_id"]:
            x
        for x in rows
    }

    pid = row["point_id"]

    if pid in existing:

        if existing[pid] == row:
            return rows

        raise ValueError(
            f"Conflicting duplicate point_id: {pid}"
        )

    return rows + [row]


def write_registry(
    rows: list[dict[str, Any]],
    csv_path: Path,
    json_path: Path,
) -> None:

    csv_path = Path(csv_path)
    json_path = Path(json_path)

    csv_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    json_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    ordered = sorted(
        rows,
        key=lambda x: x["point_id"],
    )

    ids = [r["point_id"] for r in ordered]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate registry point IDs.")

    for row in ordered:
        validate_row(row)

    json_tmp = None
    csv_tmp = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=json_path.parent,
            prefix=".registry_",
            suffix=".json.tmp",
            delete=False,
        ) as f:

            json_tmp = Path(f.name)

            json.dump(
                ordered,
                f,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )

            f.write("\n")
            f.flush()
            os.fsync(f.fileno())

        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            dir=csv_path.parent,
            prefix=".registry_",
            suffix=".csv.tmp",
            delete=False,
        ) as f:

            csv_tmp = Path(f.name)

            w = csv.DictWriter(
                f,
                fieldnames=DATASET_FIELDS,
            )

            w.writeheader()

            for row in ordered:

                out = dict(row)

                out["elements"] = json.dumps(
                    out["elements"],
                    sort_keys=True,
                )

                out["ngridk"] = "x".join(
                    str(x) for x in out["ngridk"]
                )

                out["failure_subclass"] = json.dumps(
                    out["failure_subclass"],
                    sort_keys=True,
                )

                w.writerow(out)

            f.flush()
            os.fsync(f.fileno())

        # JSON is the authoritative registry.
        # CSV is its derived representation.

        os.replace(json_tmp, json_path)
        os.replace(csv_tmp, csv_path)

    finally:

        for tmp in (json_tmp, csv_tmp):

            if tmp is not None:
                tmp.unlink(missing_ok=True)


def sha256_file(
    path: Path,
) -> str:

    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()
