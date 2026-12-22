#!/usr/bin/env python3
"""
elk_f0_updated.py
====================

Research-grade F0 foundation utility for the ELK automation project.

This refactored version intentionally uses only 12 user-defined functions plus
one frozen F0Protocol dataclass.  The reduction is a software-architecture
change only: it does NOT relax the frozen numerical physics, provenance, input
validation, or run-health checks.

F0 scope
--------
F0 prepares and optionally executes ONE ELK ground-state SCF calculation at a
user-specified (k-distance, RGKMAX) **candidate parameter point** for an ordered
3D bulk crystal under a frozen non-spin-polarized PBEsol protocol.

IMPORTANT: F0 converts the requested k-distance into a candidate integer `ngridk`
mesh. That mesh is NOT a converged or recommended mesh. Numerical convergence
will only be determined later by comparing multiple independent F0 points.

F0 deliberately does NOT:
  * decide whether a material is magnetic,
  * optimize k-points or RGKMAX,
  * declare numerical convergence from one calculation,
  * optimize gmaxvr/nempty/smearing,
  * perform SOC, DFT+U, relaxations, DOS, bands, or phonons,
  * submit jobs to SLURM/PBS or implement automatic recovery.

Those tasks belong to later stages (F1/F2/F4 and CPC workflow development).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Keep imports soft so `show-protocol` still works on a login/laptop where
# pymatgen is not installed.  Physics commands fail explicitly when needed.
_IMPORT_ERROR: Exception | None = None
try:
    import numpy as np
    import pymatgen
    from pymatgen.core import Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
except Exception as exc:  # pragma: no cover - environment dependent
    np = None  # type: ignore[assignment]
    pymatgen = None  # type: ignore[assignment]
    Structure = Any  # type: ignore[misc,assignment]
    SpacegroupAnalyzer = None  # type: ignore[assignment]
    _IMPORT_ERROR = exc


# =============================================================================
# Frozen scientific constants and protocol
# =============================================================================
ANGSTROM_TO_BOHR = 1.8897261254578281
HARTREE_TO_EV = 27.211386245988
SOFTWARE_VERSION = "ELK-F0-code-v0.2"


@dataclass(frozen=True)
class F0Protocol:
    """Numerical contract for the F0 pilot.

    Any intentional scientific change requires a NEW protocol_id.  Do not
    silently change a value after part of a dataset has already been generated.
    """

    protocol_id: str = "ELK-F0-v0.1"
    expected_elk_version: str = "11.0.2"

    # Ground-state SCF only.
    task: int = 0

    # ELK native PBEsol identifier.
    xctype: tuple[int, int, int] = (22, 0, 0)

    # Core F0 branch: no automatic magnetic-state inference and no SOC.
    spinpol: bool = False
    spinorb: bool = False

    # Primitive standardization is done externally with pymatgen, so ELK should
    # not independently change the crystal representation again.
    primcell: bool = False

    # K-space policy: explicit mesh from continuous requested k-distance.
    autokpt: bool = False
    vkloff: tuple[float, float, float] = (0.0, 0.0, 0.0)
    reducek: int = 1

    # LAPW / density-potential representation.
    isgkmax: int = -1  # ELK 11.0.2: average muffin-tin radius defines gkmax.
    gmaxvr: float = 12.0
    rmtscf: float = 1.0
    rmtdelta: float = 0.05
    mrmtav: int = 0
    lmaxapw: int = 8
    lmaxi: int = 2
    lmaxo: int = 6
    lradstp: int = 4
    nempty: float = 4.0

    # Fixed Fermi-Dirac smearing.  autoswidth is deliberately disabled so a
    # k-point scan does not simultaneously alter the electronic temperature.
    stype: int = 3
    swidth: float = 0.001  # Hartree
    autoswidth: bool = False

    # Inner SCF tolerances are tighter than the later 1 meV/atom outer target.
    epsengy: float = 1.0e-6
    epspot: float = 1.0e-7
    epslat: float = 1.0e-6
    maxscl: int = 200

    # Metadata-only target for the future F2/F4 convergence analysis.
    energy_tol_mev_per_atom: float = 1.0


PROTOCOL = F0Protocol()


# =============================================================================
# 1/12. Provenance helper
# =============================================================================
def sha256_file(path: Path) -> str | None:
    """Return a SHA-256 fingerprint for a file, or None if it does not exist."""
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# =============================================================================
# 2/12. Structure validation + primitive standardization
# =============================================================================
def validate_and_standardize_structure(
    structure_path: Path,
    symprec: float,
    angle_tolerance: float,
) -> tuple[Any, Any, dict[str, Any]]:
    """Read, validate, and standardize one crystal to a primitive cell.

    Returns
    -------
    original_structure, primitive_structure, symmetry_metadata

    Scientific boundary
    -------------------
    A pymatgen Structure is periodic even for a slab containing artificial
    vacuum.  Therefore this function cannot prove that the file is a genuine
    3D bulk crystal.  Dataset curation must enforce that domain separately.
    """
    if _IMPORT_ERROR is not None:
        raise RuntimeError(
            "F0 physics commands require numpy and pymatgen. Install them with "
            "`python -m pip install numpy pymatgen`."
        ) from _IMPORT_ERROR

    structure_path = structure_path.resolve()
    if not structure_path.is_file():
        raise FileNotFoundError(f"Structure file not found: {structure_path}")
    if symprec <= 0 or angle_tolerance < 0:
        raise ValueError("symprec must be > 0 and angle_tolerance must be >= 0.")

    original = Structure.from_file(str(structure_path))

    # F0 intentionally excludes partial occupancy/disorder.  ELK may be able to
    # represent many complicated cases, but they would not belong to a clean,
    # uniform numerical-convergence dataset without additional modelling.
    if len(original) == 0:
        raise ValueError("Structure contains no atomic sites.")
    if not original.is_ordered:
        raise ValueError(
            "F0 accepts only fully ordered structures. Resolve partial occupancies "
            "or disorder before entering the F0 workflow."
        )
    if not math.isfinite(original.volume) or original.volume <= 0:
        raise ValueError("Structure has a non-positive or non-finite volume.")

    for site in original:
        try:
            _ = site.specie.symbol
        except Exception as exc:
            raise ValueError(
                "Every site must map unambiguously to an elemental ELK species file."
            ) from exc

    analyzer = SpacegroupAnalyzer(
        original,
        symprec=symprec,
        angle_tolerance=angle_tolerance,
    )
    primitive = analyzer.get_primitive_standard_structure(
        international_monoclinic=True,
        keep_site_properties=False,
    )
    if primitive is None or len(primitive) == 0:
        raise ValueError("Could not construct a primitive standardized structure.")
    if not primitive.is_ordered:
        raise ValueError("Primitive standardization produced a disordered structure.")

    # Recompute symmetry for the exact structure that will be sent to ELK.
    final_analyzer = SpacegroupAnalyzer(
        primitive,
        symprec=symprec,
        angle_tolerance=angle_tolerance,
    )
    symmetry = {
        "space_group_symbol": final_analyzer.get_space_group_symbol(),
        "space_group_number": int(final_analyzer.get_space_group_number()),
        "crystal_system": str(final_analyzer.get_crystal_system()),
        "lattice_type": str(final_analyzer.get_lattice_type()),
        "point_group_symbol": str(final_analyzer.get_point_group_symbol()),
        "symprec_angstrom": float(symprec),
        "angle_tolerance_deg": float(angle_tolerance),
    }
    return original, primitive, symmetry


# =============================================================================
# 3/12. Stable scientific structure identifier
# =============================================================================
def structure_hash(structure: Any) -> str:
    """Hash the standardized primitive lattice + wrapped fractional coordinates."""
    sites = []
    for site in structure:
        frac = [round(float(x % 1.0), 12) for x in site.frac_coords]
        sites.append({"element": site.specie.symbol, "frac": frac})
    sites.sort(key=lambda item: (item["element"], *item["frac"]))

    payload = {
        "lattice_angstrom": [
            [round(float(x), 12) for x in row]
            for row in structure.lattice.matrix
        ],
        "sites": sites,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# =============================================================================
# 4/12. Core reciprocal-space physics
# =============================================================================
def kmesh_from_kdistance(
    structure: Any,
    requested_kdist_inv_angstrom: float,
) -> tuple[tuple[int, int, int], float, tuple[float, float, float]]:
    """Convert a requested continuous k-distance into a candidate ELK `ngridk`.

    This is a geometric discretization only. It does NOT establish convergence.

    pymatgen's reciprocal_lattice uses the solid-state 2*pi convention.  For
    each reciprocal lattice vector b_i we use

        N_i = ceil(|b_i| / d_requested)

    and then record the ACTUAL directional spacing

        d_i = |b_i| / N_i.

    Because the mesh must contain integer N_i, the requested and effective
    k-distances are generally not identical.  Later ML/data analysis should use
    the effective value associated with the mesh that was truly calculated.
    """
    if _IMPORT_ERROR is not None:
        raise RuntimeError("numpy/pymatgen are required for k-mesh generation.") from _IMPORT_ERROR
    if not math.isfinite(requested_kdist_inv_angstrom) or requested_kdist_inv_angstrom <= 0:
        raise ValueError("k-distance must be a positive finite value in 1/Angstrom.")

    b_lengths = np.linalg.norm(structure.lattice.reciprocal_lattice.matrix, axis=1)
    mesh_array = np.maximum(
        np.ceil(b_lengths / requested_kdist_inv_angstrom).astype(int),
        1,
    )
    spacings = b_lengths / mesh_array
    mesh = tuple(int(x) for x in mesh_array)
    directional = tuple(float(x) for x in spacings)
    effective = float(np.max(spacings))
    return mesh, effective, directional


# =============================================================================
# 5/12. ELK species-library validation
# =============================================================================
def validate_species_files(structure: Any, species_dir: Path) -> dict[str, str]:
    """Check and fingerprint exactly the elemental species files used by ELK."""
    species_dir = species_dir.resolve()
    if not species_dir.is_dir():
        raise FileNotFoundError(f"Species directory not found: {species_dir}")

    elements: list[str] = []
    for site in structure:
        symbol = site.specie.symbol
        if symbol not in elements:
            elements.append(symbol)

    hashes: dict[str, str] = {}
    missing: list[str] = []
    for element in elements:
        species_file = species_dir / f"{element}.in"
        if not species_file.is_file():
            missing.append(str(species_file))
        else:
            hashes[element] = sha256_file(species_file) or "unavailable"

    if missing:
        raise FileNotFoundError("Missing ELK species files:\n  " + "\n  ".join(missing))
    return hashes


# =============================================================================
# 6/12. Deterministic ELK input writer
# =============================================================================
def write_elk_input(
    structure: Any,
    destination: Path,
    species_dir: Path,
    ngridk: tuple[int, int, int],
    rgkmax: float,
    protocol: F0Protocol = PROTOCOL,
) -> None:
    """Write the complete frozen F0 `elk.in` for one parameter point."""
    if _IMPORT_ERROR is not None:
        raise RuntimeError("numpy/pymatgen are required for ELK input generation.") from _IMPORT_ERROR
    if not math.isfinite(rgkmax) or rgkmax <= 0:
        raise ValueError("RGKMAX must be a positive finite value.")
    if any(int(n) < 1 for n in ngridk):
        raise ValueError("All ngridk components must be >= 1.")

    tf = lambda value: ".true." if value else ".false."
    species_path = str(species_dir.resolve())
    if not species_path.endswith(os.sep):
        species_path += os.sep

    lines = [
        "! Generated by elk_f0_updated.py",
        f"! Software: {SOFTWARE_VERSION}",
        f"! Protocol: {protocol.protocol_id}",
        "! Scope: non-spin-polarized PBEsol ground-state SCF only",
        "! IMPORTANT: ngridk below is a CANDIDATE mesh generated from the",
        "! user-requested k-distance. F0 has NOT tested or established",
        "! k-point convergence or RGKMAX convergence for this calculation.",
        "",
        "tasks",
        str(protocol.task),
        "",
        "xctype",
        f"{protocol.xctype[0]} {protocol.xctype[1]} {protocol.xctype[2]}",
        "",
        "spinpol",
        tf(protocol.spinpol),
        "",
        "spinorb",
        tf(protocol.spinorb),
        "",
        "primcell",
        tf(protocol.primcell),
        "",
        "avec",
    ]

    # pymatgen lattice vectors are Angstrom; ELK avec is in Bohr.
    for vector in structure.lattice.matrix:
        v_bohr = np.asarray(vector, dtype=float) * ANGSTROM_TO_BOHR
        lines.append("  " + "  ".join(f"{x:20.12f}" for x in v_bohr))

    lines += ["", "sppath", f"'{species_path}'", "", "atoms"]

    # Keep first-appearance species ordering deterministic without an extra helper.
    elements: list[str] = []
    grouped: dict[str, list[Any]] = {}
    for site in structure:
        symbol = site.specie.symbol
        if symbol not in grouped:
            elements.append(symbol)
            grouped[symbol] = []
        grouped[symbol].append(np.mod(site.frac_coords, 1.0))

    lines.append(str(len(elements)))
    for element in elements:
        lines.append(f"'{element}.in'")
        lines.append(str(len(grouped[element])))
        for frac in grouped[element]:
            lines.append("  " + "  ".join(f"{float(x):16.12f}" for x in frac))

    # Explicit k-point policy. `ngridk` here is ONLY a candidate mesh generated
    # from the user-requested continuous k-distance. F0 does not test whether
    # this mesh is dense enough for convergence. `autokpt` is intentionally
    # disabled because the research target is a physically defined k-distance.
    lines += [
        "",
        "autokpt",
        tf(protocol.autokpt),
        "",
        "ngridk",
        f"{ngridk[0]} {ngridk[1]} {ngridk[2]}",
        "",
        "vkloff",
        " ".join(f"{x:.8f}" for x in protocol.vkloff),
        "",
        "reducek",
        str(protocol.reducek),
        "",
        "rgkmax",
        f"{rgkmax:.10f}",
        "",
        "isgkmax",
        str(protocol.isgkmax),
        "",
        "gmaxvr",
        f"{protocol.gmaxvr:.10f}",
        "",
        "rmtscf",
        f"{protocol.rmtscf:.10f}",
        "",
        "rmtdelta",
        f"{protocol.rmtdelta:.10f}",
        "",
        "mrmtav",
        str(protocol.mrmtav),
        "",
        "lmaxapw",
        str(protocol.lmaxapw),
        "",
        "lmaxi",
        str(protocol.lmaxi),
        "",
        "lmaxo",
        str(protocol.lmaxo),
        "",
        "lradstp",
        str(protocol.lradstp),
        "",
        "nempty",
        f"{protocol.nempty:.10f}",
        "",
        "stype",
        str(protocol.stype),
        "",
        "swidth",
        f"{protocol.swidth:.12e}",
        "",
        "autoswidth",
        tf(protocol.autoswidth),
        "",
        "epsengy",
        f"{protocol.epsengy:.12e}",
        "",
        "epspot",
        f"{protocol.epspot:.12e}",
        "",
        "epslat",
        f"{protocol.epslat:.12e}",
        "",
        "maxscl",
        str(protocol.maxscl),
        "",
    ]

    destination.write_text("\n".join(lines))


# =============================================================================
# 7/12. Conservative ELK output parser
# =============================================================================
def parse_run(run_dir: Path, return_code: int | None = None) -> dict[str, Any]:
    """Parse operational/SCF health for one F0 calculation.

    IMPORTANT: this function NEVER declares k-point/RGKMAX convergence.  It only
    decides whether this single parameter point produced sufficiently healthy
    output to be considered later in F2/F4 convergence analysis.
    """
    run_dir = run_dir.resolve()
    info_path = run_dir / "INFO.OUT"
    energy_path = run_dir / "TOTENERGY.OUT"
    denergy_path = run_dir / "DTOTENERGY.OUT"

    info = info_path.read_text(errors="replace") if info_path.is_file() else ""
    stdout = (run_dir / "stdout.log").read_text(errors="replace") if (run_dir / "stdout.log").is_file() else ""
    stderr = (run_dir / "stderr.log").read_text(errors="replace") if (run_dir / "stderr.log").is_file() else ""

    # Parse the last scalar from ELK scalar-output files.  Keep this logic local
    # because it is meaningful only as part of the ELK run parser.
    total_energy = None
    if energy_path.is_file():
        for raw in energy_path.read_text(errors="replace").splitlines():
            try:
                total_energy = float(raw.strip().replace("D", "E").replace("d", "e"))
            except ValueError:
                pass

    last_denergy = None
    if denergy_path.is_file():
        for raw in denergy_path.read_text(errors="replace").splitlines():
            try:
                last_denergy = float(raw.strip().replace("D", "E").replace("d", "e"))
            except ValueError:
                pass

    warning_lines: list[str] = []
    for text in (info, stdout, stderr):
        for line in text.splitlines():
            if re.search(r"\bwarning\b", line, flags=re.IGNORECASE):
                clean = line.strip()
                if clean and clean not in warning_lines:
                    warning_lines.append(clean)

    reached_max_scf = bool(
        re.search(r"Reached self-consistent loops maximum", info, flags=re.IGNORECASE)
    )
    stop_present = (run_dir / "STOP").exists()

    loop_numbers = [
        int(x)
        for x in re.findall(r"Loop number\s*:\s*(\d+)", info, flags=re.IGNORECASE)
    ]

    float_re = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?"
    rmt_values = [
        float(x.replace("D", "E").replace("d", "e"))
        for x in re.findall(
            rf"muffin-tin radius\s*:\s*({float_re})",
            info,
            flags=re.IGNORECASE,
        )
    ]
    gk_values = [
        float(x.replace("D", "E").replace("d", "e"))
        for x in re.findall(
            rf"Maximum\s+\|G\+k\|\s+for\s+APW\s+functions\s*:\s*({float_re})",
            info,
            flags=re.IGNORECASE,
        )
    ]
    gkmax = gk_values[-1] if gk_values else None

    # ELK 11.0.2 enforces a gmaxvr lower bound tied to gkmax.  We record the
    # implied bound to expose coupling rather than pretending gmaxvr is always 12.
    effective_gmaxvr_lower_bound = (
        max(PROTOCOL.gmaxvr, 2.0 * gkmax + PROTOCOL.epslat)
        if gkmax is not None
        else None
    )

    # Best-effort version extraction; binary hash remains the stronger provenance
    # identifier because INFO.OUT formatting may evolve.
    version_match = re.search(r"\bElk\s+(\d+(?:\.\d+)+)", info, flags=re.IGNORECASE)
    detected_version = version_match.group(1) if version_match else None

    if return_code is not None and return_code != 0:
        status = "FAILED_PROCESS"
    elif not info_path.is_file() or total_energy is None:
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
        "return_code": return_code,
        "elk_version_detected_best_effort": detected_version,
        "total_energy_hartree_per_cell": total_energy,
        "total_energy_ev_per_cell": (
            total_energy * HARTREE_TO_EV if total_energy is not None else None
        ),
        "last_scf_energy_change_hartree": last_denergy,
        "n_scf_loops_best_effort": max(loop_numbers) if loop_numbers else None,
        "reached_max_scf_loops": reached_max_scf,
        "stop_marker_present": stop_present,
        "warning_count": len(warning_lines),
        "warnings": warning_lines,
        "muffin_tin_radii_bohr_best_effort": rmt_values,
        "gkmax_inv_bohr_best_effort": gkmax,
        "gmaxvr_requested": PROTOCOL.gmaxvr,
        "gmaxvr_effective_lower_bound_from_gkmax": effective_gmaxvr_lower_bound,
        "files_present": {
            name: (run_dir / name).is_file()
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
            "Operational/SCF health only. The ngridk and RGKMAX used in this run "
            "are candidate test values. This is NOT a k-point or RGKMAX convergence label."
        ),
    }


# =============================================================================
# 8/12. Immutable preparation of one F0 parameter point
# =============================================================================
def prepare_run(
    structure_path: Path,
    species_dir: Path,
    elk_binary: Path,
    output_root: Path,
    requested_kdist: float,
    rgkmax: float,
    symprec: float,
    angle_tolerance: float,
    acknowledge_nonmagnetic: bool,
) -> Path:
    """Create one complete immutable F0 candidate parameter-point directory."""
    if not acknowledge_nonmagnetic:
        raise ValueError(
            "F0 does not infer magnetic ground states. Use --acknowledge-nonmagnetic "
            "only when you intentionally want the spinpol=.false. F0 protocol."
        )

    structure_path = structure_path.resolve()
    species_dir = species_dir.resolve()
    elk_binary = elk_binary.resolve()
    output_root = output_root.resolve()

    original, primitive, symmetry = validate_and_standardize_structure(
        structure_path,
        symprec,
        angle_tolerance,
    )
    species_hashes = validate_species_files(primitive, species_dir)
    mesh, effective_kdist, directional_spacings = kmesh_from_kdistance(
        primitive,
        requested_kdist,
    )
    shash = structure_hash(primitive)

    # Create a readable label, but never use the formula alone as scientific ID.
    material_label = re.sub(
        r"[^A-Za-z0-9._+-]+",
        "_",
        primitive.composition.reduced_formula.strip(),
    ).strip("_") or "structure"
    k_label = f"{requested_kdist:.4f}".replace("-", "m").replace(".", "p")
    r_label = f"{rgkmax:.3f}".replace("-", "m").replace(".", "p")
    point_dir = (
        output_root
        / f"{material_label}_{shash[:12]}"
        / PROTOCOL.protocol_id
        / f"candidate_kdist_{k_label}__candidate_rgkmax_{r_label}"
    )
    point_dir.mkdir(parents=True, exist_ok=True)

    # Every preparation attempt is immutable.  Repeating a point creates a new
    # attempt rather than overwriting potentially valuable failed/successful data.
    run_dir = None
    for index in range(10000):
        candidate = point_dir / f"attempt_{index:03d}"
        if not candidate.exists():
            candidate.mkdir()
            run_dir = candidate
            break
    if run_dir is None:
        raise RuntimeError(f"No free attempt directory below {point_dir}")

    suffix = structure_path.suffix.lower() or ".structure"
    shutil.copy2(structure_path, run_dir / f"source_input{suffix}")
    primitive.to(filename=str(run_dir / "primitive_standard.cif"))
    (run_dir / "primitive_standard.json").write_text(
        json.dumps(primitive.as_dict(), indent=2, sort_keys=True) + "\n"
    )

    write_elk_input(
        primitive,
        run_dir / "elk.in",
        species_dir,
        mesh,
        rgkmax,
        PROTOCOL,
    )

    metadata = {
        "status": "PREPARED",
        "convergence_status": "NOT_TESTED",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "software_version": SOFTWARE_VERSION,
        "protocol": asdict(PROTOCOL),
        "scientific_scope_warning": (
            "F0 is a non-spin-polarized fixed-geometry 3D-bulk SCF protocol. "
            "It does not infer magnetism, SOC, dimensionality, DFT+U, or numerical "
            "convergence. candidate_ngridk and rgkmax_candidate are TEST VALUES only."
        ),
        "user_acknowledged_nonmagnetic_protocol": True,
        "source": {
            "path": str(structure_path),
            "sha256": sha256_file(structure_path),
            "formula": original.composition.formula,
            "reduced_formula": original.composition.reduced_formula,
            "n_sites": len(original),
            "volume_angstrom3": float(original.volume),
        },
        "primitive_standard": {
            "structure_sha256": shash,
            "formula": primitive.composition.formula,
            "reduced_formula": primitive.composition.reduced_formula,
            "n_sites": len(primitive),
            "volume_angstrom3": float(primitive.volume),
            "volume_per_atom_angstrom3": float(primitive.volume / len(primitive)),
            "lattice_matrix_angstrom": primitive.lattice.matrix.tolist(),
            "reciprocal_matrix_inv_angstrom": (
                primitive.lattice.reciprocal_lattice.matrix.tolist()
            ),
            "symmetry": symmetry,
        },
        "parameter_point": {
            "requested_kdist_inv_angstrom": float(requested_kdist),
            "effective_kdist_inv_angstrom": float(effective_kdist),
            "directional_k_spacings_inv_angstrom": list(directional_spacings),
            "candidate_ngridk": list(mesh),
            "rgkmax_candidate": float(rgkmax),
            "convergence_status": "NOT_TESTED",
            "candidate_only": True,
        },
        "elk": {
            "expected_version": PROTOCOL.expected_elk_version,
            "binary_path": str(elk_binary),
            "binary_exists": elk_binary.is_file(),
            "binary_sha256": sha256_file(elk_binary),
            "species_dir": str(species_dir),
            "species_file_sha256": species_hashes,
            "elk_in_sha256": sha256_file(run_dir / "elk.in"),
        },
        "software_environment": {
            "python": sys.version,
            "python_executable": sys.executable,
            "pymatgen": getattr(pymatgen, "__version__", "unknown"),
            "numpy": getattr(np, "__version__", "unknown"),
            "platform": platform.platform(),
            "hostname": platform.node(),
        },
        "execution": None,
        "parsed_result": None,
    }
    (run_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    return run_dir


# =============================================================================
# 9/12. ELK execution inside an existing compute environment
# =============================================================================
def execute_run(
    run_dir: Path,
    command: list[str] | None,
    omp_threads: int | None,
    timeout_seconds: int | None,
) -> int:
    """Execute one already-prepared F0 attempt.

    This is NOT a scheduler.  On an HPC system, invoke it inside an allocated
    SLURM/PBS job or provide the appropriate launcher through `--command`.
    """
    run_dir = run_dir.resolve()
    metadata_path = run_dir / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"metadata.json not found in {run_dir}")
    metadata = json.loads(metadata_path.read_text())

    if metadata.get("execution") is not None:
        raise RuntimeError(
            "This attempt has already been executed. Prepare a new immutable attempt "
            "instead of overwriting the old one."
        )

    elk_binary = Path(metadata["elk"]["binary_path"])
    if command is None:
        if not elk_binary.is_file():
            raise FileNotFoundError(f"ELK binary not found: {elk_binary}")
        command = [str(elk_binary)]
    if not command:
        raise ValueError("Execution command is empty.")

    env = os.environ.copy()
    if omp_threads is not None:
        if omp_threads < 1:
            raise ValueError("--omp-threads must be >= 1.")
        env["OMP_NUM_THREADS"] = str(omp_threads)

    # Fresh F0 ground-truth points must not accidentally inherit manual STOP or
    # restart markers. Production recovery/restart logic belongs to the CPC layer.
    for marker in ("STOP", "RESTART"):
        if (run_dir / marker).exists():
            raise RuntimeError(
                f"Refusing to run because {marker} exists in {run_dir}. "
                "Inspect the attempt or prepare a new one."
            )

    started = datetime.now(timezone.utc)
    timed_out = False
    with (run_dir / "stdout.log").open("w") as out, (run_dir / "stderr.log").open("w") as err:
        try:
            completed = subprocess.run(
                command,
                cwd=run_dir,
                stdout=out,
                stderr=err,
                env=env,
                timeout=timeout_seconds,
                check=False,
            )
            return_code = int(completed.returncode)
        except subprocess.TimeoutExpired:
            return_code = 124
            timed_out = True

    finished = datetime.now(timezone.utc)
    metadata["execution"] = {
        "started_utc": started.isoformat(),
        "finished_utc": finished.isoformat(),
        "wall_time_seconds_measured_by_wrapper": (finished - started).total_seconds(),
        "command": command,
        "command_shell_escaped": " ".join(shlex.quote(x) for x in command),
        "return_code": return_code,
        "timed_out": timed_out,
        "omp_num_threads": env.get("OMP_NUM_THREADS"),
        "hostname": platform.node(),
        "slurm_job_id": env.get("SLURM_JOB_ID"),
        "slurm_job_name": env.get("SLURM_JOB_NAME"),
        "slurm_cpus_on_node": env.get("SLURM_CPUS_ON_NODE"),
        "slurm_ntasks": env.get("SLURM_NTASKS"),
    }
    metadata["parsed_result"] = parse_run(run_dir, return_code=return_code)
    metadata["status"] = metadata["parsed_result"]["status"]
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return return_code


# =============================================================================
# 10/12. Compact dataset/audit summary
# =============================================================================
def write_summary_csv(root: Path, destination: Path) -> int:
    """Write one CSV row per F0 attempt below a campaign root.

    The summary preserves `convergence_status=NOT_TESTED` because F0 does not
    compare parameter points or assign convergence labels.
    """
    rows: list[dict[str, Any]] = []
    for metadata_path in root.resolve().rglob("metadata.json"):
        try:
            metadata = json.loads(metadata_path.read_text())
        except Exception:
            continue

        primitive = metadata.get("primitive_standard", {})
        symmetry = primitive.get("symmetry", {})
        point = metadata.get("parameter_point", {})
        result = metadata.get("parsed_result") or {}
        rows.append(
            {
                "run_dir": str(metadata_path.parent),
                "status": metadata.get("status"),
                "convergence_status": metadata.get("convergence_status", "NOT_TESTED"),
                "formula": primitive.get("reduced_formula"),
                "structure_hash": primitive.get("structure_sha256"),
                "space_group": symmetry.get("space_group_number"),
                "crystal_system": symmetry.get("crystal_system"),
                "n_sites": primitive.get("n_sites"),
                "requested_kdist_invA": point.get("requested_kdist_inv_angstrom"),
                "effective_kdist_invA": point.get("effective_kdist_inv_angstrom"),
                "candidate_ngridk": "x".join(map(str, point.get("candidate_ngridk", []))),
                "rgkmax_candidate": point.get("rgkmax_candidate"),
                "energy_Ha_cell": result.get("total_energy_hartree_per_cell"),
                "last_dE_Ha": result.get("last_scf_energy_change_hartree"),
                "warning_count": result.get("warning_count"),
                "n_scf_loops": result.get("n_scf_loops_best_effort"),
            }
        )

    fields = [
        "run_dir",
        "status",
        "convergence_status",
        "formula",
        "structure_hash",
        "space_group",
        "crystal_system",
        "n_sites",
        "requested_kdist_invA",
        "effective_kdist_invA",
        "candidate_ngridk",
        "rgkmax_candidate",
        "energy_Ha_cell",
        "last_dE_Ha",
        "warning_count",
        "n_scf_loops",
    ]
    destination = destination.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


# =============================================================================
# 11/12. CLI definition
# =============================================================================
def build_parser() -> argparse.ArgumentParser:
    """Define the small command-line interface without polluting main()."""
    parser = argparse.ArgumentParser(
        description=(
            "ELK-F0 preparation/execution utility. One CANDIDATE parameter point per "
            "attempt; generated ngridk/RGKMAX values are NOT convergence validated."
        )
    )
    sub = parser.add_subparsers(dest="command_name", required=True)

    prepare = sub.add_parser("prepare", help="Prepare one structure or all *.cif files in a directory.")
    prepare.add_argument("--input", required=True, type=Path)
    prepare.add_argument("--species-dir", required=True, type=Path)
    prepare.add_argument("--elk", required=True, type=Path)
    prepare.add_argument("--output-root", type=Path, default=Path("calculations_f0"))
    prepare.add_argument("--kdist", required=True, type=float, help="Requested candidate spacing in 1/Angstrom; F0 does not optimize it.")
    prepare.add_argument("--rgkmax", required=True, type=float, help="Candidate RGKMAX test value; F0 does not optimize it.")
    prepare.add_argument("--symprec", type=float, default=0.01)
    prepare.add_argument("--angle-tolerance", type=float, default=5.0)
    prepare.add_argument(
        "--acknowledge-nonmagnetic",
        action="store_true",
        help=(
            "Required acknowledgement that F0 uses spinpol=.false.; this is not "
            "an automatic proof that the material is non-magnetic."
        ),
    )

    run = sub.add_parser("run", help="Execute one prepared attempt in the current compute environment.")
    run.add_argument("run_dir", type=Path)
    run.add_argument("--omp-threads", type=int)
    run.add_argument("--timeout-seconds", type=int)
    run.add_argument(
        "--command",
        nargs=argparse.REMAINDER,
        help="Optional launcher, e.g. --command srun -n 1 /path/to/elk",
    )

    inspect = sub.add_parser("inspect", help="Re-parse an existing attempt and update metadata.json.")
    inspect.add_argument("run_dir", type=Path)

    summary = sub.add_parser("summary", help="Create a CSV summary below an output root.")
    summary.add_argument("root", type=Path)
    summary.add_argument("--output", type=Path, default=Path("f0_summary.csv"))

    sub.add_parser("show-protocol", help="Print the frozen F0 protocol as JSON.")
    return parser


# =============================================================================
# 12/12. Program dispatcher
# =============================================================================
def main() -> int:
    """Dispatch CLI commands; keep scientific logic in independently testable functions."""
    parser = build_parser()
    args = parser.parse_args()

    if args.command_name == "show-protocol":
        payload = {
            "software_version": SOFTWARE_VERSION,
            "protocol": asdict(PROTOCOL),
            "candidate_mesh_policy": (
                "requested k-distance -> candidate ngridk only; convergence NOT tested in F0"
            ),
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if args.command_name == "prepare":
        input_path = args.input.resolve()
        if input_path.is_file():
            inputs = [input_path]
        elif input_path.is_dir():
            inputs = sorted(input_path.glob("*.cif"))
            if not inputs:
                raise FileNotFoundError(f"No *.cif files found in {input_path}")
        else:
            raise FileNotFoundError(f"Input path not found: {input_path}")

        prepared = 0
        failed = 0
        for structure_path in inputs:
            try:
                run_dir = prepare_run(
                    structure_path=structure_path,
                    species_dir=args.species_dir,
                    elk_binary=args.elk,
                    output_root=args.output_root,
                    requested_kdist=args.kdist,
                    rgkmax=args.rgkmax,
                    symprec=args.symprec,
                    angle_tolerance=args.angle_tolerance,
                    acknowledge_nonmagnetic=args.acknowledge_nonmagnetic,
                )
                prepared += 1
                metadata = json.loads((run_dir / "metadata.json").read_text())
                point = metadata["parameter_point"]
                mesh_text = "x".join(map(str, point["candidate_ngridk"]))
                print(f"PREPARED  {structure_path.name} -> {run_dir}")
                print(
                    f"          Candidate ngridk = {mesh_text}; "
                    f"candidate RGKMAX = {point['rgkmax_candidate']:.6g}"
                )
                print(
                    "          WARNING: candidate values only; "
                    "k-point/RGKMAX convergence status = NOT_TESTED"
                )
            except Exception as exc:
                failed += 1
                print(f"FAILED    {structure_path.name}: {exc}", file=sys.stderr)

        print(f"\nPrepared: {prepared}  Failed: {failed}")
        return 1 if failed else 0

    if args.command_name == "run":
        command = args.command or None
        if command and command[0] == "--":
            command = command[1:]
        return execute_run(
            args.run_dir,
            command=command,
            omp_threads=args.omp_threads,
            timeout_seconds=args.timeout_seconds,
        )

    if args.command_name == "inspect":
        run_dir = args.run_dir.resolve()
        metadata_path = run_dir / "metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"metadata.json not found in {run_dir}")
        metadata = json.loads(metadata_path.read_text())
        return_code = (
            (metadata.get("execution") or {}).get("return_code")
            if metadata.get("execution")
            else None
        )
        result = parse_run(run_dir, return_code=return_code)
        metadata["parsed_result"] = result
        metadata["status"] = result["status"]
        metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.command_name == "summary":
        count = write_summary_csv(args.root, args.output)
        print(f"Wrote {count} rows to {args.output.resolve()}")
        return 0

    parser.error("Unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
