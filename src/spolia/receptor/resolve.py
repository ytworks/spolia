"""Shared, read-only resolution of a prepared receptor."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from spolia.config.models import SpoliaConfig
from spolia.core.paths import Workdir


def resolve_receptor(wd: Workdir, cfg: SpoliaConfig) -> dict[str, Any]:
    """Pick the prepared receptor, or explain exactly what to do instead."""
    from spolia.core.errors import ReceptorAmbiguous, ReceptorNotPrepared
    from spolia.core.hashing import short
    from spolia.receptor.prepare import (
        clean_params,
        filtering_is_current,
        read_meta,
        receptor_key_for,
    )

    found: list[dict[str, Any]] = []
    for d in wd.iter_prepared_receptors():
        meta = read_meta(d / "meta.json")
        if meta:
            found.append(meta)

    if not found:
        raise ReceptorNotPrepared(
            f"No prepared receptor in {wd.root}.",
            details={"searched": str(wd.receptor_cache)},
        )

    wanted = cfg.dock.receptor
    pdb = cfg.receptor.pdb

    def matches_key(meta: dict[str, Any]) -> bool:
        key = str(meta.get("receptor_key", ""))
        return wanted in (key, short(key), key.split(":", 1)[-1])

    if wanted:
        matches = [m for m in found if matches_key(m)]
        if matches:
            # An explicit key pins a historical preparation, even if its
            # original PDB is no longer available. The box must still match.
            pdb = None
        else:
            source = Path(wanted).expanduser().resolve()
            matches = [
                m
                for m in found
                if m.get("pdb") and Path(m["pdb"]).expanduser().resolve() == source
            ]
            if matches and pdb and Path(pdb).expanduser().resolve() != source:
                raise ReceptorAmbiguous(
                    "dock.receptor and receptor.pdb refer to different structures.",
                    details={"dock.receptor": wanted, "receptor.pdb": pdb},
                    hint="Set both paths to the same PDB or choose a prepared receptor key.",
                )
            pdb = wanted
        if not matches:
            raise ReceptorAmbiguous(
                f"No prepared receptor matches {wanted!r}.",
                details={
                    "requested": wanted,
                    "available": [
                        {"receptor_key": m.get("receptor_key"), "pdb": m.get("pdb")}
                        for m in found
                    ],
                },
            )
        found = matches

    # An explicitly configured box is a requirement, not a preference. Falling
    # back to a receptor prepared with a different box answered a question
    # about box A while the caller asked about box B, and looked successful.
    box = cfg.receptor.box
    if box.is_complete:
        from spolia.core.errors import ReceptorNotPrepared as _NotPrepared
        from spolia.core.hashing import box_key as make_box_key

        want_box = make_box_key(center=box.center, size=box.size)
        boxed = [m for m in found if m.get("box_key") == want_box]
        if not boxed:
            raise _NotPrepared(
                "No receptor has been prepared for the configured box.",
                details={
                    "wanted_box": {"center": list(box.center), "size": list(box.size)},
                    "wanted_box_key": want_box,
                    "available": [
                        {
                            "receptor_key": m.get("receptor_key"),
                            "box_key": m.get("box_key"),
                            "box": m.get("box"),
                        }
                        for m in found
                    ],
                },
                hint=(
                    "Prepare the receptor for this box first: spolia receptor "
                    "prepare --pdb <file.pdb> "
                    f"--center-x {box.center[0]} --center-y {box.center[1]} "
                    f"--center-z {box.center[2]} --size-x {box.size[0]} "
                    f"--size-y {box.size[1]} --size-z {box.size[2]} --json"
                ),
            )
        found = boxed

    # A path selects the current file and cleaning policy, not every
    # preparation ever made from that filename.
    if pdb:
        key = receptor_key_for(
            cfg.receptor,
            Path(pdb).expanduser(),
            ignore_tool_versions=cfg.project.ignore_tool_versions,
        )
        found = [m for m in found if m.get("receptor_key") == key]
    elif not wanted:
        specified = cfg.receptor.model_fields_set
        params = {k: v for k, v in clean_params(cfg.receptor).items() if k in specified}
        found = [
            m
            for m in found
            if filtering_is_current(m)
            and all((m.get("clean_params") or {}).get(k) == v for k, v in params.items())
        ]
    if not found:
        raise ReceptorNotPrepared(
            "No prepared receptor matches the configured structure and preparation options.",
            hint="Prepare the configured structure with spolia receptor prepare --json.",
        )
    if len(found) > 1:
        raise ReceptorAmbiguous(
            f"{len(found)} prepared receptors exist; pass --receptor to choose.",
            details={
                "available": [
                    {
                        "receptor_key": m.get("receptor_key"),
                        "box_key": m.get("box_key"),
                        "pdb": m.get("pdb"),
                        "box": m.get("box"),
                    }
                    for m in found
                ]
            },
        )
    if (found[0].get("clean_params") or {}).get("flex_residue") or found[0].get(
        "flex_pdbqt"
    ):
        raise ReceptorNotPrepared(
            "This preparation has flexible side chains. Only rigid receptors are supported.",
            hint="Remove flex_residue and prepare a rigid structure with spolia receptor prepare --json.",
        )
    return found[0]
