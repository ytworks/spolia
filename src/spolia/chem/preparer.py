"""``library prepare``: SMILES manifest -> cached ligand PDBQT files.

Parallel over a process pool with a per-ligand timeout. Each ligand is an
independent, idempotent unit keyed by content, so a crash or an interrupt costs
at most one ligand and a re-run skips everything already on disk.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from spolia.chem import manifest
from spolia.chem.conformers import ConformerError, EmbedParams, embed
from spolia.chem.pdbqt import PdbqtError, PdbqtParams, count_torsions, to_pdbqt
from spolia.chem.standardize import standardize
from spolia.config.models import LibraryPrepareConfig
from spolia.core.hashing import ligand_key
from spolia.core.parallel import pin_threads

#: Parameters that enter ``ligand_key``.
KEY_PARAMS = (
    "num_confs",
    "etkdg_version",
    "embed_max_iters",
    "prune_rms",
    "forcefield",
    "ff_max_iters",
    "add_hydrogens",
    "rigid_macrocycles",
    "merge_nonpolar_hydrogens",
)


@dataclass(slots=True)
class Prepared:
    fragment_id: str
    ligand_key: str
    path: str
    torsdof: int
    bytes: int


@dataclass(slots=True)
class Failure:
    fragment_id: str
    smiles: str
    stage: str
    error: str


@dataclass(slots=True)
class Task:
    fragment_id: str
    smiles: str
    ligand_key: str
    out_path: str
    embed_params: dict[str, Any]
    pdbqt_params: dict[str, Any]


def prep_params(cfg: LibraryPrepareConfig) -> dict[str, Any]:
    return {k: getattr(cfg, k) for k in KEY_PARAMS}


def _embed_params(cfg: LibraryPrepareConfig) -> EmbedParams:
    return EmbedParams(
        num_confs=cfg.num_confs,
        etkdg_version=cfg.etkdg_version,
        embed_max_iters=cfg.embed_max_iters,
        prune_rms=cfg.prune_rms,
        forcefield=cfg.forcefield,
        ff_max_iters=cfg.ff_max_iters,
        add_hydrogens=cfg.add_hydrogens,
    )


def _pdbqt_params(cfg: LibraryPrepareConfig) -> PdbqtParams:
    return PdbqtParams(
        rigid_macrocycles=cfg.rigid_macrocycles,
        merge_nonpolar_hydrogens=cfg.merge_nonpolar_hydrogens,
        rigidify_bonds_smarts=tuple(cfg.rigidify_bonds_smarts)
        if hasattr(cfg, "rigidify_bonds_smarts")
        else (),
    )


def prepare_one(task: Task) -> Prepared | Failure:
    """Worker body: pure, picklable, writes exactly one file.

    Runs in a child process. Any exception is converted to a ``Failure`` so one
    bad molecule never takes down the pool.
    """
    stage = "standardize"
    try:
        # The manifest SMILES is already the outcome of whatever
        # standardization ``library import`` was asked for, so this parses it
        # as given rather than re-deciding. Re-running the default pipeline
        # here undid --no-neutralize: a charged molecule's id ended up
        # pointing at a neutral molecule's PDBQT.
        std = standardize(task.smiles, desalt=False, neutralize=False, normalize=False)
        if std is None:
            return Failure(task.fragment_id, task.smiles, stage, "could not be parsed")
        stage = "embed"
        mol = embed(
            std.mol,
            inchikey=std.inchikey,
            params=EmbedParams(**task.embed_params),
        )
        stage = "pdbqt"
        text = to_pdbqt(mol, params=PdbqtParams(**task.pdbqt_params))
        stage = "write"
        out = Path(task.out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".pdbqt.tmp")
        tmp.write_text(text)
        tmp.replace(out)  # atomic: a reader never sees a partial file
        return Prepared(
            fragment_id=task.fragment_id,
            ligand_key=task.ligand_key,
            path=str(out),
            torsdof=count_torsions(text),
            bytes=len(text.encode()),
        )
    except (ConformerError, PdbqtError) as exc:
        return Failure(task.fragment_id, task.smiles, stage, str(exc))
    except Exception as exc:
        return Failure(
            task.fragment_id, task.smiles, stage, f"{type(exc).__name__}: {exc}"
        )


def build_tasks(
    entries: list[manifest.Entry],
    cfg: LibraryPrepareConfig,
    *,
    path_for: Any,
    tool_versions: dict[str, str],
    force: bool,
) -> tuple[list[Task], list[Prepared]]:
    """Split the manifest into work to do and work already cached."""
    params = prep_params(cfg)
    embed_kw = asdict(_embed_params(cfg))
    pdbqt_kw = asdict(_pdbqt_params(cfg))

    todo: list[Task] = []
    cached: list[Prepared] = []
    for entry in entries:
        lk = ligand_key(
            inchikey=entry.fragment_id,
            prep_params=params,
            tool_versions=tool_versions,
        )
        out = path_for(lk)
        if out.is_file() and not force:
            text = out.read_text()
            cached.append(
                Prepared(
                    fragment_id=entry.fragment_id,
                    ligand_key=lk,
                    path=str(out),
                    torsdof=count_torsions(text),
                    bytes=len(text.encode()),
                )
            )
            continue
        todo.append(
            Task(
                fragment_id=entry.fragment_id,
                smiles=entry.smiles,
                ligand_key=lk,
                out_path=str(out),
                embed_params=embed_kw,
                pdbqt_params=pdbqt_kw,
            )
        )
    return todo, cached


def effective_workers(jobs: int, n_tasks: int) -> int:
    """Workers that will actually be started.

    Never more than there is work for: spawning 128 processes for 3 ligands
    costs more than it saves, and reporting 128 would be a lie.
    """
    if n_tasks <= 0:
        return 0
    return max(1, min(jobs, n_tasks, os.cpu_count() or jobs))


def run_pool(
    tasks: list[Task],
    *,
    jobs: int,
    timeout_per_ligand: float,
    on_progress: Any = None,
) -> Iterator[Prepared | Failure]:
    """Run tasks across processes, yielding results as they complete."""
    if not tasks:
        return
    pin_threads()
    if jobs <= 1 or len(tasks) == 1:
        for i, task in enumerate(tasks, 1):
            yield prepare_one(task)
            if on_progress:
                on_progress(i, len(tasks))
        return

    with ProcessPoolExecutor(max_workers=effective_workers(jobs, len(tasks))) as pool:
        futures = {pool.submit(prepare_one, t): t for t in tasks}
        for done, (fut, task) in enumerate(futures.items(), 1):
            try:
                yield fut.result(timeout=timeout_per_ligand)
            except FuturesTimeout:
                fut.cancel()
                yield Failure(
                    task.fragment_id,
                    task.smiles,
                    "timeout",
                    f"exceeded {timeout_per_ligand}s",
                )
            except Exception as exc:
                yield Failure(
                    task.fragment_id,
                    task.smiles,
                    "worker",
                    f"{type(exc).__name__}: {exc}",
                )
            if on_progress:
                on_progress(done, len(tasks))
