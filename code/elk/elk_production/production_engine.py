"""Parse scalar outputs and operational SCF outcomes from one ELK run. This does not establish k-point or basis-set convergence."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


HARTREE_TO_EV = 27.211386245988

FLOAT_RE = re.compile(
    r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?"
)


def _last_scalar(path: Path):
    """
    Parse last valid scalar from an ELK scalar-output file.
    Exact behavior follows validated F0 parsing.
    """
    value = None

    if not path.is_file():
        return None

    for raw in path.read_text(
        errors="replace"
    ).splitlines():
        try:
            value = float(
                raw.strip()
                .replace("D", "E")
                .replace("d", "e")
            )
        except ValueError:
            pass

    return value


def parse_info_gmaxvr(info: Path):
    """
    Parse actual ELK gmaxvr from INFO.OUT.

    Validated F2 wording:
        Maximum |G| for potential and density : VALUE
    """
    if not info.is_file():
        return None

    for line in info.read_text(
        errors="replace"
    ).splitlines():

        if (
            "maximum |g| for potential and density"
            in line.lower()
        ):
            vals = FLOAT_RE.findall(line)

            if vals:
                return float(
                    vals[-1]
                    .replace("D", "E")
                    .replace("d", "e")
                )

    return None


def parse_run(
    run_dir: Path,
    return_code: int | None = None,
) -> dict[str, Any]:
    """
    Parse operational/SCF health of one ELK calculation.

    IMPORTANT:
    This function does NOT declare k-point or RGKMAX convergence.
    """

    run_dir = Path(run_dir).resolve()

    info_path = run_dir / "INFO.OUT"
    energy_path = run_dir / "TOTENERGY.OUT"
    denergy_path = run_dir / "DTOTENERGY.OUT"

    info = (
        info_path.read_text(errors="replace")
        if info_path.is_file()
        else ""
    )

    stdout_path = run_dir / "stdout.log"
    stderr_path = run_dir / "stderr.log"

    stdout = (
        stdout_path.read_text(errors="replace")
        if stdout_path.is_file()
        else ""
    )

    stderr = (
        stderr_path.read_text(errors="replace")
        if stderr_path.is_file()
        else ""
    )

    total_energy = _last_scalar(
        energy_path
    )

    last_denergy = _last_scalar(
        denergy_path
    )

    # Warnings

    warning_lines = []

    for text in (
        info,
        stdout,
        stderr,
    ):
        for line in text.splitlines():

            if re.search(
                r"\bwarning\b",
                line,
                flags=re.IGNORECASE,
            ):
                clean = line.strip()

                if (
                    clean
                    and clean not in warning_lines
                ):
                    warning_lines.append(clean)

    # SCF state

    reached_max_scf = bool(
        re.search(
            r"Reached self-consistent loops maximum",
            info,
            flags=re.IGNORECASE,
        )
    )

    stop_present = (
        run_dir / "STOP"
    ).exists()

    loop_numbers = [
        int(x)
        for x in re.findall(
            r"Loop number\s*:\s*(\d+)",
            info,
            flags=re.IGNORECASE,
        )
    ]

    # RMT

    float_re = (
        r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
        r"(?:[EeDd][+-]?\d+)?"
    )

    rmt_values = [
        float(
            x.replace("D", "E")
            .replace("d", "e")
        )
        for x in re.findall(
            rf"muffin-tin radius\s*:\s*({float_re})",
            info,
            flags=re.IGNORECASE,
        )
    ]

    # Actual gkmax

    gk_values = [
        float(
            x.replace("D", "E")
            .replace("d", "e")
        )
        for x in re.findall(
            (
                rf"Maximum\s+\|G\+k\|\s+for\s+APW\s+functions"
                rf"\s*:\s*({float_re})"
            ),
            info,
            flags=re.IGNORECASE,
        )
    ]

    actual_gkmax = (
        gk_values[-1]
        if gk_values
        else None
    )

    # Actual gmaxvr

    actual_gmaxvr = parse_info_gmaxvr(
        info_path
    )

    # ELK version

    version_match = re.search(
        r"\bElk\s+(\d+(?:\.\d+)+)",
        info,
        flags=re.IGNORECASE,
    )

    detected_version = (
        version_match.group(1)
        if version_match
        else None
    )

    # F0-compatible operational status

    if (
        return_code is not None
        and return_code != 0
    ):
        status = "FAILED_PROCESS"

    elif (
        not info_path.is_file()
        or total_energy is None
    ):
        status = "FAILED_OUTPUT"

    elif reached_max_scf:
        status = "FAILED_SCF_MAX"

    elif stop_present:
        status = "STOPPED_OR_AMBIGUOUS"

    elif warning_lines:
        status = "SUCCESS_WITH_WARNINGS"

    else:
        status = "SUCCESS_CLEAN"

    return {
        "status": status,

        "return_code":
            return_code,

        "elk_version_detected_best_effort":
            detected_version,

        "total_energy_hartree_per_cell":
            total_energy,

        "total_energy_ev_per_cell":
            (
                total_energy * HARTREE_TO_EV
                if total_energy is not None
                else None
            ),

        "last_scf_energy_change_hartree":
            last_denergy,

        "n_scf_loops_best_effort":
            (
                max(loop_numbers)
                if loop_numbers
                else None
            ),

        "reached_max_scf_loops":
            reached_max_scf,

        "stop_marker_present":
            stop_present,

        "warning_count":
            len(warning_lines),

        "warnings":
            warning_lines,

        "muffin_tin_radii_bohr_best_effort":
            rmt_values,

        "gkmax_inv_bohr_best_effort":
            actual_gkmax,

        "gmaxvr_inv_bohr_best_effort":
            actual_gmaxvr,

        "files_present": {
            name: (
                run_dir / name
            ).is_file()
            for name in (
                "INFO.OUT",
                "TOTENERGY.OUT",
                "DTOTENERGY.OUT",
                "STATE.OUT",
                "KPOINTS.OUT",
                "GAP.OUT",
            )
        },

        "scientific_interpretation": (
            "Operational/SCF health only. "
            "This is NOT a k-point or RGKMAX convergence label."
        ),
    }


# Production execution helpers

import json
import shutil
import time


def patch_scalar(
    path: Path,
    keyword: str,
    value: float,
):
    """
    Patch exactly one scalar ELK input keyword.

    Logic inherited verbatim from the validated F2 executor.
    """

    path = Path(path)

    lines = path.read_text().splitlines()

    matches = [
        i for i, line in enumerate(lines)
        if line.strip().lower() == keyword.lower()
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one {keyword}; "
            f"found {len(matches)}"
        )

    key_index = matches[0]

    value_index = None

    for i in range(
        key_index + 1,
        len(lines),
    ):
        x = lines[i].strip()

        if not x:
            continue

        if x.startswith("!"):
            continue

        value_index = i
        break

    if value_index is None:
        raise RuntimeError(
            f"No value found after {keyword}"
        )

    old = lines[value_index].strip()

    lines[value_index] = (
        f"{value:.10f}"
    )

    path.write_text(
        "\n".join(lines) + "\n"
    )

    return old


def prepare_parameter_point(
    *,
    f0,
    structure_path: Path,
    species_dir: Path,
    elk_binary: Path,
    output_root: Path,
    point: dict[str, Any],
) -> dict[str, Any]:
    """
    Prepare exactly one production ELK parameter point.

    No ELK execution occurs here.

    Required point fields:
        point_id
        kdist_invA
        ngridk
        rgkmax
        eta_G
        gkmax_inv_bohr
        gmaxvr_inv_bohr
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

    output_root = Path(
        output_root
    )

    point_id = str(
        point["point_id"]
    )

    if not structure_path.is_file():
        raise FileNotFoundError(
            structure_path
        )

    if output_root.exists():
        raise RuntimeError(
            f"Run directory exists for {point_id}: "
            f"{output_root}\n"
            "Do not overwrite authoritative work."
        )

    # Exact frozen F0 preparation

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
            float(
                point["kdist_invA"]
            ),

        rgkmax=
            float(
                point["rgkmax"]
            ),

        symprec=
            0.01,

        angle_tolerance=
            5.0,

        acknowledge_nonmagnetic=
            True,
    )

    run_dir = Path(
        run_dir
    )

    metadata_path = (
        run_dir /
        "metadata.json"
    )

    metadata = json.loads(
        metadata_path.read_text()
    )

    generated_mesh = list(
        metadata[
            "parameter_point"
        ][
            "candidate_ngridk"
        ]
    )

    expected_mesh = [
        int(x)
        for x in point["ngridk"]
    ]

    mesh_gate = (
        generated_mesh
        == expected_mesh
    )

    if not mesh_gate:
        raise RuntimeError(
            f"{point_id}: generated mesh mismatch: "
            f"{generated_mesh} != {expected_mesh}"
        )

    # Preserve exact F0 input and patch ONLY gmaxvr

    elk_input = (
        run_dir /
        "elk.in"
    )

    base_input = (
        run_dir /
        "elk.in.f0_base"
    )

    shutil.copy2(
        elk_input,
        base_input,
    )

    requested_gmaxvr = float(
        point[
            "gmaxvr_inv_bohr"
        ]
    )

    old_gmaxvr = patch_scalar(
        elk_input,
        "gmaxvr",
        requested_gmaxvr,
    )

    metadata[
        "production_parameter_point"
    ] = {
        "point_id":
            point_id,

        "kdist_invA":
            float(
                point["kdist_invA"]
            ),

        "ngridk":
            expected_mesh,

        "rgkmax":
            float(
                point["rgkmax"]
            ),

        "eta_G":
            float(
                point["eta_G"]
            ),

        "gkmax_predicted_inv_bohr":
            float(
                point[
                    "gkmax_inv_bohr"
                ]
            ),

        "gmaxvr_requested_inv_bohr":
            requested_gmaxvr,

        "gmaxvr_original_F0":
            old_gmaxvr,

        "execution_status":
            "PREPARED",
    }

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

    return {
        "point_id":
            point_id,

        "run_dir":
            str(run_dir),

        "metadata_path":
            str(metadata_path),

        "expected_ngridk":
            expected_mesh,

        "generated_ngridk":
            generated_mesh,

        "mesh_gate":
            "PASS",

        "gmaxvr_original_F0":
            old_gmaxvr,

        "gmaxvr_requested_inv_bohr":
            requested_gmaxvr,
    }


def execute_prepared_point(
    *,
    f0,
    run_dir: Path,
    omp_threads: int = 32,
    timeout_seconds: int = 14400,
) -> dict[str, Any]:
    """
    Execute one already prepared production point.

    This does not generate or alter the scientific parameter point.
    """

    run_dir = Path(
        run_dir
    )

    metadata_path = (
        run_dir /
        "metadata.json"
    )

    if not metadata_path.is_file():
        raise RuntimeError(
            f"metadata.json missing: {run_dir}"
        )

    metadata = json.loads(
        metadata_path.read_text()
    )

    production = metadata.get(
        "production_parameter_point"
    )

    if not production:
        raise RuntimeError(
            "Run is not a prepared production parameter point."
        )

    if production.get(
        "execution_status"
    ) != "PREPARED":
        raise RuntimeError(
            "Prepared point has already been executed or "
            "has an unexpected execution state."
        )

    production[
        "execution_status"
    ] = "RUNNING"

    production[
        "omp_threads"
    ] = int(
        omp_threads
    )

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

    start = time.perf_counter()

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

    wall_time = (
        time.perf_counter()
        - start
    )

    final_metadata = json.loads(
        metadata_path.read_text()
    )

    production = final_metadata[
        "production_parameter_point"
    ]

    production[
        "execution_status"
    ] = "FINISHED"

    production[
        "return_code"
    ] = int(
        rc
    )

    production[
        "wall_time_seconds"
    ] = float(
        wall_time
    )

    metadata_path.write_text(
        json.dumps(
            final_metadata,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

    parsed = (
        final_metadata.get(
            "parsed_result"
        )
        or {}
    )

    return {
        "point_id":
            production[
                "point_id"
            ],

        "run_dir":
            str(run_dir),

        "return_code":
            int(rc),

        "wall_time_seconds":
            float(wall_time),

        "parsed_result":
            parsed,
    }
