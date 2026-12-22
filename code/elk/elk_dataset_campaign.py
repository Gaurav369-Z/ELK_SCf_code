#!/usr/bin/env python3

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import tempfile
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from elk_production import WORKFLOW_VERSION


ROOT = Path(
    "/path/to/ELK_PROJECT"
)

POLICY = (
    ROOT
    / "manifests"
    / "elk_production_parameter_campaign_v1.json"
)

DATASET = (
    ROOT
    / "elk_dataset"
    / "dataset.json"
)

CAMPAIGN_STATE = (
    ROOT
    / "elk_dataset"
    / "campaign_state.json"
)

SINGLE_POINT_DRIVER = (
    ROOT
    / "elk_single_point_production.py"
)


def utc_now():
    return datetime.now(
        timezone.utc
    ).isoformat()


def material_id_from_cif(path: Path) -> str:
    """
    Prefer canonical MC3D ID when present.
    Otherwise use sanitized filename stem.
    """

    m = re.search(
        r"(mc3d-\d+)",
        path.stem,
        flags=re.IGNORECASE,
    )

    if m:
        return m.group(1).lower()

    material_id = re.sub(
        r"[^A-Za-z0-9_.-]+",
        "_",
        path.stem,
    ).strip("_")

    if not material_id:
        raise ValueError(
            f"Cannot create material ID from {path.name}"
        )

    return material_id


def load_dataset():
    if not DATASET.is_file():
        return []

    return json.loads(
        DATASET.read_text()
    )


def save_state(state):

    CAMPAIGN_STATE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    tmp = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=CAMPAIGN_STATE.parent,
            prefix=".campaign_state_",
            suffix=".tmp",
            delete=False,
        ) as f:

            tmp = Path(f.name)

            json.dump(
                state,
                f,
                indent=2,
                sort_keys=True,
            )

            f.write("\n")
            f.flush()
            os.fsync(f.fileno())

        os.replace(tmp, CAMPAIGN_STATE)

    finally:

        if tmp is not None:
            tmp.unlink(missing_ok=True)


def point_id(
    material_id,
    kdist,
    rgkmax,
    eta,
):
    return (
        f"{material_id}"
        f"__k{float(kdist):.6f}"
        f"__R{float(rgkmax):.6f}"
        f"__eta{float(eta):.6f}"
    )


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Unattended ELK dataset campaign over a folder of CIF files."
        )
    )

    parser.add_argument(
        "--input-dir",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip authoritative dataset points already completed.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of CIF files to process.",
    )

    args = parser.parse_args()

    input_dir = args.input_dir.resolve()

    if not input_dir.is_dir():
        raise SystemExit(
            f"Input directory does not exist: {input_dir}"
        )

    if not POLICY.is_file():
        raise SystemExit(
            f"Campaign policy missing: {POLICY}"
        )

    if not SINGLE_POINT_DRIVER.is_file():
        raise SystemExit(
            f"Single-point driver missing: {SINGLE_POINT_DRIVER}"
        )

    policy = json.loads(
        POLICY.read_text()
    )

    canonical_points = (
        policy["design"]["points"]
    )

    if len(canonical_points) != 15:
        raise SystemExit(
            "Frozen campaign policy does not contain 15 points."
        )

    cif_files = sorted(
        input_dir.glob("*.cif")
    )

    if args.limit is not None:
        cif_files = cif_files[
            :args.limit
        ]

    if not cif_files:
        raise SystemExit(
            f"No CIF files found in {input_dir}"
        )

    # exclusive master campaign lock.

    lock_path = DATASET.parent / "production_campaign.lock"

    lock_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    campaign_lock = lock_path.open("a+")

    try:

        fcntl.flock(
            campaign_lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )

    except BlockingIOError:

        raise SystemExit(
            "FAIL: another production campaign is active."
        )

    print("Exclusive campaign lock = PASS")

    # Reject duplicate material identifiers before execution.

    discovered_ids = [
        material_id_from_cif(cif)
        for cif in cif_files
    ]

    if len(discovered_ids) != len(set(discovered_ids)):

        raise SystemExit(
            "FAIL: duplicate material IDs in input folder."
        )

    print("Input material ID uniqueness = PASS")

    dataset_rows = load_dataset()

    authoritative_ids = {
        row["point_id"]
        for row in dataset_rows
    }

    state = {
        "workflow_version":
            WORKFLOW_VERSION,

        "campaign_policy":
            str(POLICY),

        "input_dir":
            str(input_dir),

        "started_utc":
            utc_now(),

        "updated_utc":
            utc_now(),

        "n_cifs_discovered":
            len(cif_files),

        "materials":
            {},
    }

    print("=" * 100)
    print("ELK AUTONOMOUS DATASET CAMPAIGN")
    print("=" * 100)
    print("workflow        =", WORKFLOW_VERSION)
    print("input directory =", input_dir)
    print("CIF files       =", len(cif_files))
    print("points/material =", len(canonical_points))
    print(
        "maximum canonical rows =",
        len(cif_files)
        * len(canonical_points),
    )
    print()

    for material_index, cif in enumerate(
        cif_files,
        start=1,
    ):

        mid = material_id_from_cif(
            cif
        )

        print()
        print("=" * 100)
        print(
            f"MATERIAL {material_index}/{len(cif_files)}"
        )
        print("ID  =", mid)
        print("CIF =", cif.name)
        print("=" * 100)

        state["materials"][mid] = {
            "cif":
                str(cif),

            "status":
                "RUNNING",

            "started_utc":
                utc_now(),

            "completed_points":
                0,

            "skipped_points":
                0,

            "failed_wrapper_points":
                [],

            "invalid_points":
                0,

            "scientifically_labeled_points":
                0,
        }

        save_state(state)

        # Check source identity before accepting recorded points.

        source_sha = hashlib.sha256(
            cif.read_bytes()
        ).hexdigest()

        identity_path = (
            DATASET.parent / "material_identity" /
            f"{mid}.json"
        )

        previous_rows = [
            r for r in load_dataset()
            if r["material_id"] == mid
        ]

        identity_ok = True

        if identity_path.is_file():

            identity = json.loads(
                identity_path.read_text()
            )

            identity_ok = (
                identity["material_id"] == mid
                and identity["source_sha256"] == source_sha
                and all(
                    r["structure_hash"]
                    == identity["structure_hash"]
                    for r in previous_rows
                )
            )

        elif previous_rows:

            # Verify legacy material geometry before registering
            # its source identity.

            from elk_production.rmt_probe import load_frozen_f0

            from elk_production.structure_preflight import (
                run_structure_preflight,
            )

            f0 = load_frozen_f0(
                ROOT.parent / "releases" /
                "F0_VALIDATED_v0.1" / "elk_f0_updated.py",
                Path("/path/to/elk-11.0.2/src/elk"),
            )

            preflight = run_structure_preflight(
                f0=f0,
                structure_path=cif,
            )

            identity_ok = (
                preflight["intrinsic_structure_gate"] == "PASS"
                and all(
                    r["structure_hash"]
                    == preflight["structure_hash"]
                    for r in previous_rows
                )
            )

            if identity_ok:

                identity_path.parent.mkdir(
                    parents=True, exist_ok=True
                )

                tmp = identity_path.with_suffix(".json.tmp")

                tmp.write_text(
                    json.dumps({
                        "material_id": mid,
                        "structure_hash":
                            preflight["structure_hash"],
                        "source_sha256": source_sha,
                    }, indent=2, sort_keys=True)
                )

                tmp.replace(identity_path)

        if not identity_ok:

            state["materials"][mid]["status"] = "QUARANTINED"

            state["materials"][mid]["reason"] = (
                "STRUCTURE_IDENTITY_MISMATCH"
            )

            save_state(state)

            print("QUARANTINE: material identity mismatch.")

            continue

        material_abort = False

        for parameter_index, values in enumerate(
            canonical_points,
            start=1,
        ):

            kdist, rgkmax, eta = [
                float(x)
                for x in values
            ]

            pid = point_id(
                mid,
                kdist,
                rgkmax,
                eta,
            )

            # Refresh dataset before every point because
            # previous subprocess may have appended a row.
            dataset_rows = load_dataset()

            recorded = {
                row["point_id"]: row
                for row in dataset_rows
            }

            if pid in recorded:

                previous = recorded[pid]

                rec = state["materials"][mid]

                rec["skipped_points"] += 1

                if (
                    previous["binary_target"] in (0, 1)
                    and previous["parameter_execution_gate"] == "PASS"
                ):

                    rec["scientifically_labeled_points"] += 1

                    print(
                        f"[{parameter_index:02d}/15] "
                        f"SKIP_AUTHORITATIVE {pid}"
                    )

                else:

                    rec["invalid_points"] += 1

                    print(
                        f"[{parameter_index:02d}/15] "
                        f"SKIP_CENSORED {pid}"
                    )

                save_state(state)

                continue

            print()
            print(
                f"[{parameter_index:02d}/15] RUN {pid}"
            )

            cmd = [
                sys.executable,
                str(
                    SINGLE_POINT_DRIVER
                ),
                "--structure",
                str(cif),
                "--material-id",
                mid,
                "--kdist",
                str(kdist),
                "--rgkmax",
                str(rgkmax),
                "--eta",
                str(eta),
            ]

            result = subprocess.run(
                cmd,
                cwd=ROOT,
            )

            if result.returncode != 0:

                print(
                    "WRAPPER/INFRA FAILURE:",
                    pid,
                    "return_code =",
                    result.returncode,
                )

                state[
                    "materials"
                ][mid][
                    "failed_wrapper_points"
                ].append({
                    "point_id":
                        pid,

                    "return_code":
                        result.returncode,

                    "utc":
                        utc_now(),
                })

                state[
                    "materials"
                ][mid][
                    "status"
                ] = "QUARANTINED"

                save_state(state)

                # Do not waste 14 additional attempts when
                # structure/species/provenance infrastructure
                # itself is invalid.
                material_abort = True

                break

            # Wrapper success only means that the point was
            # processed and committed. It does NOT necessarily
            # mean that a binary scientific label exists.

            latest_rows = load_dataset()

            committed = next(
                (
                    row
                    for row in latest_rows
                    if row["point_id"] == pid
                ),
                None,
            )

            if committed is None:
                raise RuntimeError(
                    f"Point completed but dataset row is missing: {pid}"
                )

            if committed.get("binary_target") in (0, 1):

                state["materials"][mid][
                    "scientifically_labeled_points"
                ] += 1

            if committed.get("binary_target") is None:

                state[
                    "materials"
                ][mid][
                    "invalid_points"
                ] += 1

                print(
                    "CENSORED/INVALID SCIENTIFIC POINT:",
                    pid,
                )

            state[
                "materials"
            ][mid][
                "completed_points"
            ] += 1

            state[
                "updated_utc"
            ] = utc_now()

            save_state(state)

        if material_abort:

            print(
                "Material quarantined; continuing to next CIF."
            )

            continue

        if (
            state["materials"][mid]["invalid_points"]
            > 0
        ):
            state[
                "materials"
            ][mid][
                "status"
            ] = "COMPLETE_WITH_INVALID_POINTS"

        else:
            state[
                "materials"
            ][mid][
                "status"
            ] = "COMPLETE"

        state[
            "materials"
        ][mid][
            "finished_utc"
        ] = utc_now()

        state[
            "updated_utc"
        ] = utc_now()

        save_state(state)

        print(
            f'MATERIAL {state["materials"][mid]["status"]}: {mid}'
        )

    state[
        "finished_utc"
    ] = utc_now()

    state[
        "updated_utc"
    ] = utc_now()

    save_state(state)

    final_rows = load_dataset()

    print()
    print("=" * 100)
    print("AUTONOMOUS CAMPAIGN FINISHED")
    print("=" * 100)

    print(
        "total dataset rows =",
        len(final_rows),
    )

    complete = sum(
        x["status"] == "COMPLETE"
        for x in state[
            "materials"
        ].values()
    )

    complete_with_invalid = sum(
        x["status"] == "COMPLETE_WITH_INVALID_POINTS"
        for x in state["materials"].values()
    )

    quarantined = sum(
        x["status"] == "QUARANTINED"
        for x in state[
            "materials"
        ].values()
    )

    print(
        "materials complete =",
        complete,
    )

    print(
        "materials complete with censored points =",
        complete_with_invalid,
    )

    print(
        "materials quarantined =",
        quarantined,
    )

    print(
        "dataset =",
        DATASET,
    )

    print(
        "state   =",
        CAMPAIGN_STATE,
    )


if __name__ == "__main__":
    main()
