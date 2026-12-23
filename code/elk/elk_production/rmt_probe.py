"""
Reusable authoritative RMT probe for ELK production campaigns.

Validated behavior inherited from f2_pilot_rmt_probe_v1.py:

    probe kdist  = 0.24 1/Angstrom
    probe RGKMAX = 6.0

RMT average is inferred from ELK's actual gkmax:

    RMT_avg = probe_RGKMAX / gkmax_actual

This module deliberately reuses the frozen F0 engine.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import Any


PROBE_KDIST = 0.24
PROBE_RGKMAX = 6.0

OMP_THREADS = 32
TIMEOUT_SECONDS = 14400

EXPECTED_F0_SHA256 = (
    "3fc7a148dbe48c0c77f0d45b337ae145"
    "8490dcde690787d2a9395fb7031c3364"
)

EXPECTED_ELK_SHA256 = (
    "436615635a9450fe355d423310b90b6c"
    "72bdfa8f33fdd78a34faa2a525c89245"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def load_frozen_f0(
    f0_code: Path,
    elk_binary: Path,
):
    """
    Load the validated F0 module only after SHA256 verification.
    """

    f0_code = Path(f0_code)
    elk_binary = Path(elk_binary)

    if sha256_file(f0_code) != EXPECTED_F0_SHA256:
        raise RuntimeError(
            "Frozen F0 SHA256 mismatch."
        )

    if sha256_file(elk_binary) != EXPECTED_ELK_SHA256:
        raise RuntimeError(
            "ELK binary SHA256 mismatch."
        )

    spec = importlib.util.spec_from_file_location(
        "elk_production_frozen_f0",
        f0_code,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "Cannot import frozen F0 module."
        )

    module = importlib.util.module_from_spec(
        spec
    )

    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    return module


def evaluate_probe_result(
    *,
    return_code: int,
    parsed_result: dict[str, Any],
) -> dict[str, Any]:
    """
    Evaluate one completed RMT probe.

    Production semantics follow the authoritative F2 V2 registry:

    - RMT extraction validity is independent of final process success.
    - A process crash after ELK has reported a valid gkmax does not
      invalidate the extracted RMT average.
    """

    status = parsed_result.get(
        "status"
    )

    gkmax = parsed_result.get(
        "gkmax_inv_bohr_best_effort"
    )

    scf_loops = parsed_result.get(
        "n_scf_loops_best_effort"
    )

    rgkmax_report_present = (
        gkmax is not None
        and float(gkmax) > 0.0
    )

    scf_started = (
        scf_loops is not None
        and int(scf_loops) >= 1
    )

    if rgkmax_report_present:
        rmt_avg = (
            PROBE_RGKMAX
            / float(gkmax)
        )
    else:
        rmt_avg = None

    # Exact analytical relation used by the V2 authoritative registry.
    if (
        rmt_avg is not None
        and rmt_avg > 0.0
    ):
        reconstructed_rgkmax = (
            float(gkmax)
            * float(rmt_avg)
        )

        rmt_relation_gate = (
            abs(
                reconstructed_rgkmax
                - PROBE_RGKMAX
            )
            <= 2.0e-6
        )
    else:
        reconstructed_rgkmax = None
        rmt_relation_gate = False

    rmt_extraction_gate = (
        rgkmax_report_present
        and scf_started
        and rmt_relation_gate
        and rmt_avg is not None
        and rmt_avg > 0.0
    )

    process_gate = (
        return_code == 0
        and status in (
            "SUCCESS_CLEAN",
            "SUCCESS_WITH_WARNINGS",
        )
    )

    return {
        "probe_kdist_invA":
            PROBE_KDIST,

        "probe_rgkmax":
            PROBE_RGKMAX,

        "gkmax_actual_inv_bohr":
            gkmax,

        "rmt_avg_bohr":
            rmt_avg,

        "rgkmax_report_present":
            bool(rgkmax_report_present),

        "scf_started":
            bool(scf_started),

        "rmt_relation_gate":
            (
                "PASS"
                if rmt_relation_gate
                else "FAIL"
            ),

        "rmt_extraction_gate":
            (
                "PASS"
                if rmt_extraction_gate
                else "FAIL"
            ),

        "process_return_code":
            return_code,

        "process_status":
            status,

        "process_gate":
            (
                "PASS"
                if process_gate
                else "FAIL"
            ),

        "warnings":
            parsed_result.get(
                "warnings"
            ) or [],
    }



def run_rmt_probe(
    *,
    structure_path: Path,
    species_dir: Path,
    elk_binary: Path,
    f0_code: Path,
    output_root: Path,
    omp_threads: int = OMP_THREADS,
    timeout_seconds: int = TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """
    Execute one fresh authoritative ELK RMT probe.
    """

    structure_path = Path(
        structure_path
    )

    species_dir = Path(
        species_dir
    )

    elk_binary = Path(
        elk_binary
    )

    f0_code = Path(
        f0_code
    )

    output_root = Path(
        output_root
    )

    if not structure_path.is_file():
        raise FileNotFoundError(
            structure_path
        )

    if output_root.exists():
        raise RuntimeError(
            f"Probe output already exists: {output_root}"
        )

    f0 = load_frozen_f0(
        f0_code,
        elk_binary,
    )

    run_dir = f0.prepare_run(
        structure_path=
            structure_path,

        species_dir=
            species_dir,

        elk_binary=
            elk_binary,

        output_root=
            output_root,

        requested_kdist=
            PROBE_KDIST,

        rgkmax=
            PROBE_RGKMAX,

        symprec=
            0.01,

        angle_tolerance=
            5.0,

        acknowledge_nonmagnetic=
            True,
    )

    metadata_path = (
        run_dir / "metadata.json"
    )

    before = __import__(
        "json"
    ).loads(
        metadata_path.read_text()
    )

    rc = f0.execute_run(
        run_dir=
            run_dir,

        command=
            None,

        omp_threads=
            int(omp_threads),

        timeout_seconds=
            int(timeout_seconds),
    )

    after = __import__(
        "json"
    ).loads(
        metadata_path.read_text()
    )

    parsed = (
        after.get(
            "parsed_result"
        )
        or {}
    )

    result = evaluate_probe_result(
        return_code=
            rc,

        parsed_result=
            parsed,
    )

    result.update({
        "run_dir":
            str(run_dir),

        "candidate_ngridk":
            before[
                "parameter_point"
            ][
                "candidate_ngridk"
            ],

        "effective_kdist_invA":
            before[
                "parameter_point"
            ][
                "effective_kdist_inv_angstrom"
            ],
    })

    return result


def load_cached_rmt_probe(
    *,
    probe_root: Path,
) -> dict[str, Any] | None:
    """
    Recover one authoritative existing RMT probe.

    Returns None when no cached probe exists.

    Raises on ambiguity or invalid cached evidence.
    """

    import json

    probe_root = Path(
        probe_root
    )

    if not probe_root.exists():
        return None

    metadata_files = list(
        probe_root.rglob(
            "metadata.json"
        )
    )

    if len(metadata_files) == 0:
        return None

    if len(metadata_files) != 1:
        raise RuntimeError(
            f"Expected exactly one cached RMT probe under {probe_root}; "
            f"found {len(metadata_files)}"
        )

    metadata_path = (
        metadata_files[0]
    )

    metadata = json.loads(
        metadata_path.read_text()
    )

    parsed = (
        metadata.get(
            "parsed_result"
        )
        or {}
    )

    execution = (
        metadata.get(
            "execution"
        )
        or {}
    )

    return_code = execution.get(
        "return_code"
    )

    if return_code is None:
        raise RuntimeError(
            "Cached RMT probe has no authoritative return_code."
        )

    result = evaluate_probe_result(
        return_code=
            int(return_code),

        parsed_result=
            parsed,
    )

    if (
        result[
            "rmt_extraction_gate"
        ]
        != "PASS"
    ):
        raise RuntimeError(
            "Cached RMT probe exists but RMT extraction gate is not PASS."
        )

    result.update({
        "cached":
            True,

        "metadata_path":
            str(
                metadata_path
            ),

        "run_dir":
            str(
                metadata_path.parent
            ),
    })

    return result


def get_or_run_rmt_probe(
    *,
    structure_path: Path,
    species_dir: Path,
    elk_binary: Path,
    f0_code: Path,
    output_root: Path,
    omp_threads: int = OMP_THREADS,
    timeout_seconds: int = TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """
    Reuse an authoritative cached RMT probe if available;
    otherwise execute one fresh probe.
    """

    cached = load_cached_rmt_probe(
        probe_root=
            output_root
    )

    if cached is not None:
        return cached

    result = run_rmt_probe(
        structure_path=
            structure_path,

        species_dir=
            species_dir,

        elk_binary=
            elk_binary,

        f0_code=
            f0_code,

        output_root=
            output_root,

        omp_threads=
            omp_threads,

        timeout_seconds=
            timeout_seconds,
    )

    result[
        "cached"
    ] = False

    return result
