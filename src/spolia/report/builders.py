"""Report builders.

Four formats, one source of truth. Every one of them carries the same caveats,
because the set score invites misreading and a report is where that misreading
would do damage:

* it is not a predicted binding affinity;
* differences below ~0.5 kcal/mol are inside Vina's noise;
* optimality, when claimed, is within the shortlist and not the library;
* the implied linked molecule is usually far above lead-like size.
"""

from __future__ import annotations

import csv
import html
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

CAVEATS = (
    "The set score is NOT a predicted binding affinity. Vina scores are not "
    "additive across separate ligands -- each already carries its own "
    "desolvation and buried-surface terms, so summing them double-counts. The "
    "score ranks candidate seeds for fragment linking or merging.",
    "Differences below about 0.5 kcal/mol are inside Vina's error against "
    "experiment (2-3 kcal/mol), which is why several sets are reported rather "
    "than one winner.",
    "Where optimality is reported as proven, it is proven WITHIN THE SHORTLIST: "
    "only the top --per-subpocket poses per sub-pocket were considered, not the "
    "whole library.",
    "Docking enrichment degrades below MW 300 because scoring functions are "
    "calibrated on drug-sized ligands, so ligand efficiency is reported "
    "alongside every raw affinity.",
    "The receptor is rigid, so which sub-pockets exist is a property of the one "
    "conformer supplied.",
)


@dataclass(slots=True)
class ReportInputs:
    """Everything a report needs, already loaded."""

    sets: list[dict[str, Any]]
    search: dict[str, Any]
    space: dict[str, Any]
    subpockets: dict[str, Any]
    shortlist: dict[str, Any]
    comparison: dict[str, Any] | None
    warnings: list[dict[str, str]]
    receptor: dict[str, Any]
    #: None when the selection does not record which library it was about and
    #: the current configuration cannot establish it. Every format has to say
    #: so rather than assume a name.
    library: str | None
    spolia_version: str
    title: str | None = None

    @classmethod
    def from_payload(
        cls,
        payload: dict[str, Any],
        *,
        receptor: dict[str, Any],
        library: str | None,
        spolia_version: str,
        title: str | None = None,
    ) -> ReportInputs:
        return cls(
            sets=payload.get("sets", []),
            search=payload.get("search", {}),
            space=payload.get("space", {}),
            subpockets=payload.get("subpockets", {}),
            shortlist=payload.get("shortlist", {}),
            comparison=payload.get("comparison"),
            warnings=payload.get("warnings", []),
            receptor=receptor,
            library=library,
            spolia_version=spolia_version,
            title=title,
        )


def build_json(inputs: ReportInputs, path: Path, *, top_k: int) -> Path:
    """The machine artifact. An agent should only ever need this one."""
    payload = {
        "spolia_version": inputs.spolia_version,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "title": inputs.title or "spolia fragment sets",
        "receptor": inputs.receptor,
        "library": inputs.library,
        "search": inputs.search,
        "space": inputs.space,
        "subpockets": inputs.subpockets,
        "shortlist": inputs.shortlist,
        "comparison": inputs.comparison,
        "warnings": inputs.warnings,
        "sets": inputs.sets[:top_k],
        "caveats": list(CAVEATS),
    }
    _write(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path


def build_csv(inputs: ReportInputs, path: Path, *, top_k: int) -> Path:
    """One row per fragment, so a chemist can sort and filter in a spreadsheet."""
    fields = (
        "rank",
        "set_score",
        "set_score_per_fragment",
        "fragment_id",
        "mode_index",
        "inter",
        "ligand_efficiency",
        "heavy_atoms",
        "subpocket",
        "centroid_x",
        "centroid_y",
        "centroid_z",
        "set_clashes",
        "set_subpocket_coverage",
        "implied_linked_heavy_atoms",
        "implied_exceeds_lead_like",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields))
        writer.writeheader()
        for rank, entry in enumerate(inputs.sets[:top_k], 1):
            implied = entry.get("implied_linked", {})
            for frag in entry.get("fragments", []):
                centroid = frag.get("centroid") or [None, None, None]
                writer.writerow(
                    {
                        "rank": rank,
                        "set_score": entry.get("score"),
                        "set_score_per_fragment": entry.get("score_per_fragment"),
                        "fragment_id": frag.get("fragment_id"),
                        "mode_index": frag.get("mode_index"),
                        "inter": frag.get("inter"),
                        "ligand_efficiency": frag.get("ligand_efficiency"),
                        "heavy_atoms": frag.get("heavy_atoms"),
                        "subpocket": frag.get("subpocket"),
                        "centroid_x": centroid[0],
                        "centroid_y": centroid[1],
                        "centroid_z": centroid[2],
                        "set_clashes": entry.get("geometry", {}).get("clashes"),
                        "set_subpocket_coverage": entry.get("terms", {}).get(
                            "subpocket_coverage"
                        ),
                        "implied_linked_heavy_atoms": implied.get("heavy_atoms"),
                        "implied_exceeds_lead_like": implied.get("exceeds_lead_like"),
                    }
                )
    tmp.replace(path)
    return path


def build_markdown(inputs: ReportInputs, path: Path, *, top_k: int) -> Path:
    """For a human reading the result, with the caveats inline."""
    s = inputs.search
    lines = [
        f"# {inputs.title or 'spolia fragment sets'}",
        "",
        f"spolia {inputs.spolia_version} - "
        f"{datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "## What this is, and is not",
        "",
    ]
    lines += [f"- {c}" for c in CAVEATS]
    lines += [
        "",
        "## Search",
        "",
        "| | |",
        "|---|---|",
        f"| sampler | `{s.get('sampler')}` |",
        f"| optimality | **{s.get('optimality')}** |",
        f"| trials | {s.get('trials')} of {s.get('space_size')} encoded points |",
        f"| sub-pockets | {inputs.subpockets.get('count')} found, "
        f"{inputs.subpockets.get('occupied')} holding poses "
        f"({inputs.subpockets.get('method')} route) |",
        f"| shortlist | {inputs.shortlist.get('selected')} poses of "
        f"{inputs.shortlist.get('poses_considered')} considered |",
        "",
    ]
    if reason := s.get("sampler_reason"):
        lines += [f"Sampler chosen because: {reason}", ""]

    if inputs.warnings:
        lines += ["## Warnings", ""]
        for w in inputs.warnings:
            lines += [
                f"**{w.get('code')}** - {w.get('message')}",
                "",
                f"> {w.get('hint')}",
                "",
            ]

    if inputs.comparison:
        c = inputs.comparison
        lines += [
            "## Control",
            "",
            f"Verdict: **{c.get('verdict')}** (gap {c.get('gap')}).",
            "",
            "| sampler | best score | trials |",
            "|---|---|---|",
        ]
        for name in ("tpe", "nsga2", "random"):
            if name in c:
                lines.append(
                    f"| `{name}` | {c[name].get('best_score')} | {c[name].get('trials')} |"
                )
        lines.append("")

    lines += ["## Fragment sets", ""]
    for rank, entry in enumerate(inputs.sets[:top_k], 1):
        implied = entry.get("implied_linked", {})
        geom = entry.get("geometry", {})
        lines += [
            f"### Rank {rank} - score {entry.get('score')} "
            f"({entry.get('score_per_fragment')} per fragment)",
            "",
            f"Clashes: {geom.get('clashes')}. "
            f"Closest centroid separation: {geom.get('min_centroid_dist')} A. "
            f"Sub-pockets: {geom.get('subpockets')}.",
            "",
            "| fragment | mode | inter (kcal/mol) | ligand efficiency | heavy atoms | sub-pocket |",
            "|---|---|---|---|---|---|",
        ]
        for frag in entry.get("fragments", []):
            lines.append(
                f"| `{frag.get('fragment_id')}` | {frag.get('mode_index')} | "
                f"{frag.get('inter')} | {frag.get('ligand_efficiency')} | "
                f"{frag.get('heavy_atoms')} | {frag.get('subpocket')} |"
            )
        warn = (
            " **Above lead-like size**, so treat this as a map of sub-pocket "
            "hypotheses and growth vectors, not a blueprint for one molecule."
            if implied.get("exceeds_lead_like")
            else ""
        )
        lines += [
            "",
            f"Linked whole, this set implies {implied.get('heavy_atoms')} heavy "
            f"atoms (MW about {implied.get('approx_mw')}).{warn}",
            "",
        ]
    _write(path, "\n".join(lines) + "\n")
    return path


def build_html(
    inputs: ReportInputs, path: Path, *, top_k: int, embed_images: bool = True
) -> Path:
    """Self-contained HTML with 2D structures, for sharing.

    Structure images are inline SVG from RDKit when it is available; the report
    degrades to text rather than failing when it is not.
    """
    svgs = _structure_svgs(inputs, top_k) if embed_images else {}
    s = inputs.search
    rows: list[str] = []
    for rank, entry in enumerate(inputs.sets[:top_k], 1):
        implied = entry.get("implied_linked", {})
        geom = entry.get("geometry", {})
        cards = []
        for frag in entry.get("fragments", []):
            fid = str(frag.get("fragment_id"))
            art = svgs.get(fid, "")
            cards.append(
                f"<div class=frag>{art}"
                f"<div class=fid>{html.escape(fid)}</div>"
                f"<div class=nums>inter <b>{frag.get('inter')}</b>"
                f" &middot; LE <b>{frag.get('ligand_efficiency')}</b>"
                f" &middot; {frag.get('heavy_atoms')} heavy"
                f" &middot; sub-pocket {frag.get('subpocket')}</div></div>"
            )
        lead = (
            "<p class=warn>Above lead-like size: read this as a map of "
            "sub-pocket hypotheses and growth vectors, not a blueprint for one "
            "molecule.</p>"
            if implied.get("exceeds_lead_like")
            else ""
        )
        rows.append(
            f"<section><h3>Rank {rank} &mdash; score {entry.get('score')} "
            f"<small>({entry.get('score_per_fragment')} per fragment)</small></h3>"
            f"<p class=meta>Clashes {geom.get('clashes')} &middot; "
            f"closest centroids {geom.get('min_centroid_dist')} &Aring; &middot; "
            f"sub-pockets {html.escape(str(geom.get('subpockets')))}</p>"
            f"<div class=frags>{''.join(cards)}</div>"
            f"<p class=meta>Linked whole: {implied.get('heavy_atoms')} heavy atoms, "
            f"MW about {implied.get('approx_mw')}.</p>{lead}</section>"
        )

    warn_html = "".join(
        f"<li><code>{html.escape(str(w.get('code')))}</code> "
        f"{html.escape(str(w.get('message')))}<br><em>{html.escape(str(w.get('hint')))}</em></li>"
        for w in inputs.warnings
    )
    caveats = "".join(f"<li>{html.escape(c)}</li>" for c in CAVEATS)
    title = html.escape(inputs.title or "spolia fragment sets")

    doc = f"""<!doctype html>
<html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{ --fg:#1a1a1a; --muted:#666; --line:#e2e2e2; --bg:#fff; --card:#fafafa;
         --warn:#8a4b00; --warnbg:#fff8ed; }}
@media (prefers-color-scheme: dark) {{
  :root:not([data-theme=light]) {{ --fg:#e8e8e8; --muted:#a0a0a0; --line:#333;
    --bg:#131313; --card:#1c1c1c; --warn:#ffcc80; --warnbg:#2a1f10; }}
}}
body {{ background:var(--bg); color:var(--fg); margin:0 auto; padding:16px;
  max-width:62rem; font:16px/1.55 ui-sans-serif,system-ui,-apple-system,sans-serif; }}
h1,h2,h3 {{ line-height:1.25; }} h1 {{ font-size:1.6rem; }}
small {{ color:var(--muted); font-weight:400; }}
table {{ border-collapse:collapse; width:100%; }}
th,td {{ text-align:left; padding:6px 10px; border-bottom:1px solid var(--line); }}
section {{ border:1px solid var(--line); border-radius:10px; padding:12px 16px;
  margin:16px 0; background:var(--card); }}
.frags {{ display:flex; flex-wrap:wrap; gap:12px; }}
.frag {{ flex:1 1 180px; min-width:160px; border:1px solid var(--line);
  border-radius:8px; padding:8px; background:var(--bg); }}
.frag svg {{ width:100%; height:auto; }}
.fid {{ font:12px/1.3 ui-monospace,monospace; word-break:break-all; margin:4px 0; }}
.nums {{ font-size:12px; color:var(--muted); }}
.meta {{ color:var(--muted); font-size:14px; }}
.warn {{ background:var(--warnbg); color:var(--warn); padding:8px 12px;
  border-radius:8px; font-size:14px; }}
.caveats li {{ margin-bottom:6px; }}
code {{ font:13px/1.4 ui-monospace,monospace; }}
</style></head><body>
<h1>{title}</h1>
<p class=meta>spolia {html.escape(inputs.spolia_version)} &middot;
{datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")} &middot;
library <code>{html.escape(inputs.library or "unknown")}</code></p>

<h2>What this is, and is not</h2>
<ul class=caveats>{caveats}</ul>

<h2>Search</h2>
<table>
<tr><th>sampler</th><td><code>{html.escape(str(s.get("sampler")))}</code></td></tr>
<tr><th>optimality</th><td><b>{html.escape(str(s.get("optimality")))}</b></td></tr>
<tr><th>trials</th><td>{s.get("trials")} of {s.get("space_size")} encoded points</td></tr>
<tr><th>sub-pockets</th><td>{inputs.subpockets.get("count")} found,
{inputs.subpockets.get("occupied")} holding poses
({html.escape(str(inputs.subpockets.get("method")))} route)</td></tr>
<tr><th>shortlist</th><td>{inputs.shortlist.get("selected")} poses of
{inputs.shortlist.get("poses_considered")} considered</td></tr>
</table>
{f"<h2>Warnings</h2><ul>{warn_html}</ul>" if warn_html else ""}
<h2>Fragment sets</h2>
{"".join(rows)}
</body></html>
"""
    _write(path, doc)
    return path


def _structure_svgs(inputs: ReportInputs, top_k: int) -> dict[str, str]:
    """2D depictions keyed by fragment id, empty if RDKit is unavailable."""
    smiles = {
        str(f.get("fragment_id")): f.get("smiles")
        for entry in inputs.sets[:top_k]
        for f in entry.get("fragments", [])
        if f.get("smiles")
    }
    if not smiles:
        return {}
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem.Draw import rdMolDraw2D
    except ImportError:
        return {}
    RDLogger.DisableLog("rdApp.*")

    out: dict[str, str] = {}
    for fid, smi in smiles.items():
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        drawer = rdMolDraw2D.MolDraw2DSVG(220, 150)
        opts = drawer.drawOptions()
        opts.clearBackground = False
        rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
        drawer.FinishDrawing()
        svg = drawer.GetDrawingText()
        out[fid] = svg[svg.index("<svg") :] if "<svg" in svg else ""
    return out


def build_complex_pdb(
    path: Path,
    *,
    receptor_pdbqt: Path,
    poses: list[dict[str, Any]],
) -> Path:
    """Receptor plus the chosen poses in one PDB, openable in PyMOL.

    Each fragment becomes its own chain so they can be coloured separately.
    """
    lines: list[str] = [
        "REMARK   spolia: receptor plus one selected fragment set.",
        "REMARK   Each fragment is a separate chain, residue LIG.",
        "REMARK   The set score is NOT a predicted affinity; see report.json.",
    ]
    serial = 1
    for line in receptor_pdbqt.read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            # Renumber the serial but keep every other column exactly as the
            # prepared receptor had it.
            lines.append(f"ATOM  {serial:>5d}{line[11:54]}  1.00  0.00")
            serial += 1
    lines.append("TER")

    chains = "ABCDEFGH"
    for index, pose in enumerate(poses):
        chain = chains[index % len(chains)]
        for atom_index, (element, (x, y, z)) in enumerate(
            zip(pose["elements"], pose["coords"], strict=True), 1
        ):
            lines.append(
                _hetatm_line(
                    serial=serial,
                    name=f"{element}{atom_index}",
                    resname="LIG",
                    chain=chain,
                    resseq=index + 1,
                    x=x,
                    y=y,
                    z=z,
                    element=element,
                )
            )
            serial += 1
        lines.append("TER")
    lines.append("END")
    _write(path, "\n".join(lines) + "\n")
    return path


def _hetatm_line(
    *,
    serial: int,
    name: str,
    resname: str,
    chain: str,
    resseq: int,
    x: float,
    y: float,
    z: float,
    element: str,
) -> str:
    """One PDB HETATM record, built by column.

    The columns are fixed-width and unforgiving: resName is 18-20 and chainID
    is 22 (1-indexed). Assembling this with an f-string by eye put the chain
    one column early, so every fragment came back on the blank chain and could
    not be coloured separately in a viewer.
    """
    row = [" "] * 80
    row[0:6] = "HETATM"
    row[6:11] = f"{serial:>5d}"
    # Atom names of fewer than four characters start at column 14.
    row[12:16] = f"{name:<4s}"[:4] if len(name) >= 4 else f" {name:<3s}"
    row[17:20] = f"{resname:>3s}"
    row[21] = chain
    row[22:26] = f"{resseq:>4d}"
    row[30:38] = f"{x:>8.3f}"
    row[38:46] = f"{y:>8.3f}"
    row[46:54] = f"{z:>8.3f}"
    row[54:60] = "  1.00"
    row[60:66] = "  0.00"
    row[76:78] = f"{element:>2s}"
    return "".join(row).rstrip()


def build_sdf(path: Path, *, poses: list[dict[str, Any]]) -> Path:
    """The chosen fragments as a multi-molecule SDF, with their docked pose."""
    blocks: list[str] = []
    for pose in poses:
        coords = pose["coords"]
        elements = pose["elements"]
        header = [
            str(pose.get("fragment_id", "fragment")),
            "  spolia",
            "",
            f"{len(coords):3d}  0  0  0  0  0  0  0  0  0999 V2000",
        ]
        atoms = [
            f"{x:10.4f}{y:10.4f}{z:10.4f} {el:<3s} 0  0  0  0  0  0  0  0  0  0  0  0"
            for el, (x, y, z) in zip(elements, coords, strict=True)
        ]
        props = [
            "M  END",
            "> <inter_kcal_per_mol>",
            str(pose.get("inter", "")),
            "",
            "> <ligand_efficiency>",
            str(pose.get("ligand_efficiency", "")),
            "",
            "> <subpocket>",
            str(pose.get("subpocket", "")),
            "",
            "> <note>",
            "Score is a ranking signal, not a predicted affinity.",
            "",
            "$$$$",
        ]
        blocks.append("\n".join(header + atoms + props))
    _write(path, "\n".join(blocks) + "\n")
    return path


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
