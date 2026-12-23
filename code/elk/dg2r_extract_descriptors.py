#!/usr/bin/env python3

import csv
import json
import hashlib
import math
import traceback

from pathlib import Path
from collections import Counter
from statistics import mean, pstdev

import numpy as np

from elk_production.rmt_probe import load_frozen_f0

from elk_production.structure_preflight import (
    run_structure_preflight,
)

ROOT = Path.cwd()

POOL = (
    ROOT / "f2_source_mc3d"
    / "f2_prototype_candidate_pool_v2.csv"
)

SOURCE = (
    ROOT / "f2_source_mc3d/cifs"
    / "mc3d-pbesol-v2-cifs"
)

OUTPUT = ROOT / "production_collection_v2"

STRUCTURES = OUTPUT / "standardized_structures"

F0_CODE = (
    ROOT.parent / "releases"
    / "F0_VALIDATED_v0.1"
    / "elk_f0_updated.py"
)

ELK = Path(
    "/path/to/elk-11.0.2/src/elk"
)

OUTPUT.mkdir(parents=True, exist_ok=True)
STRUCTURES.mkdir(parents=True, exist_ok=True)

# Verify frozen F0 and ELK provenance.
# This loads the structure processing module.
# It does not execute ELK.

f0 = load_frozen_f0(F0_CODE, ELK)

with POOL.open(newline="") as f:
    candidates = list(csv.DictReader(f))

assert len(candidates) == 581

assert len({
    r["mc3d_id"] for r in candidates
}) == len(candidates)


def sha256_file(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def stats(values, prefix):

    arr = [
        float(x)
        for x in values
        if x is not None
        and math.isfinite(float(x))
    ]

    if not arr:

        return {
            f"{prefix}_mean": None,
            f"{prefix}_min": None,
            f"{prefix}_max": None,
            f"{prefix}_std": None,
            f"{prefix}_range": None,
            f"{prefix}_valid_fraction": 0.0,
        }

    return {
        f"{prefix}_mean": mean(arr),
        f"{prefix}_min": min(arr),
        f"{prefix}_max": max(arr),
        f"{prefix}_std": pstdev(arr),
        f"{prefix}_range": max(arr) - min(arr),
        f"{prefix}_valid_fraction":
            len(arr) / len(values),
    }


def element_property(element, name):

    try:

        value = getattr(element, name, None)

        if value is None:
            return None

        value = float(value)

        return value if math.isfinite(value) else None

    except (ValueError, TypeError, AttributeError):

        return None


results = []
errors = []

print("=" * 90)
print("DG.2R.1 PHYSICS-INFORMED DESCRIPTOR EXTRACTION")
print("=" * 90)
print("Candidates:", len(candidates))
print("ELK calculations required: ZERO")
print()


for index, row in enumerate(candidates, 1):

    mid = row["mc3d_id"]

    cif = SOURCE / row["filename"]

    try:

        if not cif.is_file():
            raise FileNotFoundError(cif)

        # 1. Frozen structure validation

        preflight = run_structure_preflight(
            f0=f0,
            structure_path=cif,
        )

        if preflight["intrinsic_structure_gate"] != "PASS":

            raise ValueError(
                "Intrinsic structure preflight failed."
            )

        _, primitive, _ = (
            f0.validate_and_standardize_structure(
                cif,
                0.01,
                5.0,
            )
        )

        if not primitive.is_ordered:

            raise ValueError(
                "Disordered standardized structure."
            )

        natoms = len(primitive)

        if natoms <= 0:
            raise ValueError("Empty primitive cell.")

        # 2. Composition and atomic descriptors

        elements = [
            site.specie
            for site in primitive
        ]

        atomic_numbers = [
            float(e.Z)
            for e in elements
        ]

        electronegativities = [
            element_property(e, "X")
            for e in elements
        ]

        atomic_radii = [
            element_property(e, "atomic_radius")
            for e in elements
        ]

        composition = (
            primitive.composition
            .fractional_composition
            .get_el_amt_dict()
        )

        fractions = list(composition.values())

        composition_entropy = -sum(
            x * math.log(x)
            for x in fractions
            if x > 0
        )

        chemical_system = "-".join(
            sorted(composition)
        )

        # 3. Direct and reciprocal lattice

        lengths = sorted(
            float(x)
            for x in primitive.lattice.abc
        )

        angles = sorted(
            float(x)
            for x in primitive.lattice.angles
        )

        reciprocal = sorted(
            float(x)
            for x in (
                primitive.lattice
                .reciprocal_lattice
                .lengths
            )
        )

        volume = float(primitive.volume)

        # 4. Periodic nearest-neighbor distances

        # Includes periodic images, including for
        # primitive cells containing only one atom.

        cutoff = max(
            float(x)
            for x in primitive.lattice.abc
        ) + 0.1

        center, neighbor, offsets, distances = (
            primitive.get_neighbor_list(
                r=cutoff
            )
        )

        nearest = np.full(
            natoms,
            np.inf,
            dtype=float,
        )

        for i, d in zip(center, distances):

            d = float(d)

            if d > 1.0e-6:

                nearest[int(i)] = min(
                    nearest[int(i)],
                    d,
                )

        if not np.isfinite(nearest).all():

            raise ValueError(
                "Nearest-neighbor extraction incomplete."
            )

        # 5. Store standardized geometry

        geometry_file = (
            STRUCTURES / f"{mid}.json"
        )

        geometry_file.write_text(
            json.dumps(
                primitive.as_dict(),
                indent=2,
                sort_keys=True,
                allow_nan=False,
            ) + "\n"
        )

        # 6. Assemble descriptor record

        record = {

            **row,

            "source_cif":
                str(cif.resolve()),

            "source_sha256":
                sha256_file(cif),

            "standardized_structure_file":
                str(geometry_file.resolve()),

            "structure_hash":
                preflight["structure_hash"],

            "standardized_formula":
                primitive.composition.reduced_formula,

            "standardized_spacegroup":
                preflight["space_group_number"],

            "primitive_natoms":
                natoms,

            "chemical_system":
                chemical_system,

            "composition_fractions":
                composition,

            "composition_entropy":
                composition_entropy,

            "n_elements_standardized":
                len(composition),

            "volume_A3":
                volume,

            "volume_per_atom_A3":
                volume / natoms,

            "density_g_cm3":
                float(primitive.density),

            "lattice_length_min_A":
                lengths[0],

            "lattice_length_mid_A":
                lengths[1],

            "lattice_length_max_A":
                lengths[2],

            "lattice_anisotropy":
                lengths[2] / lengths[0],

            "lattice_angle_min_deg":
                angles[0],

            "lattice_angle_mid_deg":
                angles[1],

            "lattice_angle_max_deg":
                angles[2],

            "reciprocal_min_invA":
                reciprocal[0],

            "reciprocal_mid_invA":
                reciprocal[1],

            "reciprocal_max_invA":
                reciprocal[2],

            "reciprocal_anisotropy":
                reciprocal[2] / reciprocal[0],

            "nearest_neighbor_min_A":
                float(nearest.min()),

            "nearest_neighbor_mean_A":
                float(nearest.mean()),

            "nearest_neighbor_max_A":
                float(nearest.max()),

            "nearest_neighbor_std_A":
                float(nearest.std()),

            **stats(
                atomic_numbers,
                "atomic_number"
            ),

            **stats(
                electronegativities,
                "electronegativity"
            ),

            **stats(
                atomic_radii,
                "atomic_radius"
            ),

        }

        results.append(record)

        print(
            f"[{index:03d}/581]",
            mid,
            record["standardized_formula"],
            "| atoms =", natoms,
            "| descriptors = PASS",
            flush=True,
        )

    except Exception as exc:

        errors.append({

            "mc3d_id": mid,

            "filename": row["filename"],

            "error": str(exc),

            "traceback": traceback.format_exc(),

        })

        print(
            f"[{index:03d}/581]",
            mid,
            "| FAILED:",
            str(exc),
            flush=True,
        )


# Save results

json_path = OUTPUT / "material_descriptors.json"

json_path.write_text(
    json.dumps(
        results,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"
)

csv_path = OUTPUT / "material_descriptors.csv"

if results:

    with csv_path.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0]),
        )

        writer.writeheader()

        for row in results:

            out = dict(row)

            out["composition_fractions"] = json.dumps(
                out["composition_fractions"],
                sort_keys=True,
            )

            writer.writerow(out)

error_path = OUTPUT / "descriptor_errors.json"

error_path.write_text(
    json.dumps(
        errors,
        indent=2,
        sort_keys=True,
    ) + "\n"
)


# Preliminary descriptor audit

hash_counts = Counter(
    r["structure_hash"]
    for r in results
)

duplicate_hash_groups = {
    h: n
    for h, n in hash_counts.items()
    if n > 1
}

summary = {

    "parent_candidates":
        len(candidates),

    "successful_descriptors":
        len(results),

    "failed_descriptors":
        len(errors),

    "unique_structure_hashes":
        len(hash_counts),

    "repeated_hash_groups":
        len(duplicate_hash_groups),

    "prototype_distribution":
        dict(Counter(
            r["prototype_family"]
            for r in results
        )),

    "primitive_natoms_distribution":
        dict(Counter(
            r["primitive_natoms"]
            for r in results
        )),

    "unique_chemical_systems":
        len({
            r["chemical_system"]
            for r in results
        }),

    "unique_elements":
        sorted({
            e
            for r in results
            for e in r["composition_fractions"]
        }),

    "incomplete_electronegativity_records":
        sum(
            r["electronegativity_valid_fraction"] < 1
            for r in results
        ),

    "incomplete_atomic_radius_records":
        sum(
            r["atomic_radius_valid_fraction"] < 1
            for r in results
        ),

    "elk_executions": 0,

}

summary_path = OUTPUT / "descriptor_summary.json"

summary_path.write_text(
    json.dumps(
        summary,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ) + "\n"
)

print()
print("=" * 90)
print("DG.2R.1 DESCRIPTOR EXTRACTION SUMMARY")
print("=" * 90)

print(json.dumps(summary, indent=2))

print()
print("Descriptor CSV:", csv_path)
print("Descriptor JSON:", json_path)
print("Error report:", error_path)
print("Summary:", summary_path)

print()
print(
    "DG_2R_1_DESCRIPTOR_EXTRACTION =",
    "PASS" if len(results) == 581 else "REVIEW_REQUIRED"
)

