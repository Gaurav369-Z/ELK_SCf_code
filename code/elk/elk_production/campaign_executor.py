"""Determine pending parameter points and their center, axial and corner execution order. Outcomes are assigned independently for each point."""

from __future__ import annotations

from typing import Any


def point_design_class(
    point: dict[str, Any],
) -> str:

    k = float(point["kdist_invA"])
    r = float(point["rgkmax"])
    eta = float(point["eta_G"])

    n_center = sum(
        (
            k == 0.12,
            r == 8.0,
            eta == 1.2,
        )
    )

    if n_center == 3:
        return "CENTER"

    if n_center == 2:
        return "AXIAL"

    if n_center == 0:
        return "CORNER"

    raise RuntimeError(
        f"Unexpected FCCCD point: "
        f"k={k}, R={r}, eta={eta}"
    )


def execution_priority(
    point: dict[str, Any],
) -> tuple:

    cls = point_design_class(
        point
    )

    rank = {
        "CENTER": 0,
        "AXIAL": 1,
        "CORNER": 2,
    }[cls]

    # Deterministic ordering within each class.
    return (
        rank,
        float(point["kdist_invA"]),
        float(point["rgkmax"]),
        float(point["eta_G"]),
        int(point["campaign_order"]),
    )


def ordered_campaign_points(
    campaign: dict[str, Any],
) -> list[dict[str, Any]]:

    points = [
        dict(p)
        for p in campaign["points"]
    ]

    for p in points:
        p["design_class"] = (
            point_design_class(p)
        )

    return sorted(
        points,
        key=execution_priority,
    )


def build_execution_plan(
    *,
    campaign: dict[str, Any],
    dataset_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Compare one canonical 15-point campaign against the authoritative dataset.
    """

    ordered = ordered_campaign_points(
        campaign
    )

    existing = {
        row["point_id"]:
            row
        for row in dataset_rows
    }

    plan = []

    for execution_order, point in enumerate(
        ordered,
        start=1,
    ):

        pid = point["point_id"]

        if pid in existing:
            status = "SKIP_AUTHORITATIVE"

            existing_class = (
                existing[pid].get(
                    "execution_class"
                )
            )

        else:
            status = "PENDING"
            existing_class = None

        plan.append({
            **point,

            "execution_order":
                execution_order,

            "plan_status":
                status,

            "existing_execution_class":
                existing_class,
        })

    pending = [
        x
        for x in plan
        if x["plan_status"] == "PENDING"
    ]

    skipped = [
        x
        for x in plan
        if x["plan_status"] == "SKIP_AUTHORITATIVE"
    ]

    counts = {
        "CENTER":
            sum(
                x["design_class"] == "CENTER"
                for x in plan
            ),

        "AXIAL":
            sum(
                x["design_class"] == "AXIAL"
                for x in plan
            ),

        "CORNER":
            sum(
                x["design_class"] == "CORNER"
                for x in plan
            ),
    }

    if counts != {
        "CENTER": 1,
        "AXIAL": 6,
        "CORNER": 8,
    }:
        raise RuntimeError(
            f"Unexpected FCCCD topology: {counts}"
        )

    return {
        "material_id":
            campaign["material_id"],

        "canonical_points":
            len(plan),

        "already_authoritative":
            len(skipped),

        "pending_points":
            len(pending),

        "design_counts":
            counts,

        "plan":
            plan,
    }
