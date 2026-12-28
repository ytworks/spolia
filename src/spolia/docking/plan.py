"""Which docks the current configuration asks for.

Three callers need the same answer and must not disagree about it:

* ``dock run`` decides what to compute and what is already cached;
* ``select run`` decides which cached poses are in scope -- without this it
  read every pose for the receptor and box, so fragments from a library the
  caller did not ask for, or docked under different parameters, could be
  selected and reported as a result;
* ``status`` decides whether the dock stage is done.

So the mapping from (library manifest, dock parameters) to ``dock_key`` lives
here once rather than inline in each command.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from spolia.config.models import SpoliaConfig
from spolia.core.paths import Workdir

#: Dock parameters that enter ``dock_key``.
#:
#: ``seed`` belongs here because the workers derive each ligand's Vina seed
#: from it: leaving it out meant ``dock run --seed 43`` reported 30 cache hits
#: for poses computed with seed 42, i.e. it answered a question it had not been
#: asked.
KEY_PARAMS = (
    "engine",
    "score_fn",
    "exhaustiveness",
    "num_modes",
    "energy_range",
    "min_rmsd",
)


@dataclass(frozen=True, slots=True)
class PlannedDock:
    fragment_id: str
    ligand_key: str
    dock_key: str
    pdbqt: Path
    #: Whether the ligand PDBQT this dock needs is on disk.
    prepared: bool


@dataclass(frozen=True, slots=True)
class DockPlan:
    """Every dock the current configuration implies, prepared or not."""

    library: str
    docks: tuple[PlannedDock, ...]
    unprepared: tuple[str, ...]
    manifest_rows: int
    dock_params: dict[str, object]
    tool_versions: dict[str, str]

    @property
    def dock_keys(self) -> frozenset[str]:
        """Every dock this configuration implies.

        Deliberately not filtered by ``prepared``: a ``dock_key`` is derived
        from the manifest and the parameters, so a pose database copied from
        another machine stays selectable even where the ligand PDBQT cache was
        not copied with it.
        """
        return frozenset(d.dock_key for d in self.docks)

    @property
    def prepared_docks(self) -> tuple[PlannedDock, ...]:
        """The subset that can actually be docked here."""
        return tuple(d for d in self.docks if d.prepared)

    def limited(self, *, shard: str | None, max_fragments: int) -> DockPlan:
        """The plan ``dock run`` would actually execute.

        ``status`` has to apply the same limits, or it reports 29 of 30
        outstanding for a run that is a complete no-op and keeps handing back
        the same command.
        """
        docks = self.docks
        if shard:
            from spolia.core.hashing import derive_seed

            index, _, count = shard.partition("/")
            i, n = int(index), int(count)
            docks = tuple(
                d for d in docks if derive_seed("shard.v1", d.dock_key, bits=31) % n == i
            )
        if max_fragments:
            docks = docks[:max_fragments]
        if docks == self.docks:
            return self
        return DockPlan(
            library=self.library,
            docks=docks,
            unprepared=tuple(
                f for f in self.unprepared if f in {d.fragment_id for d in docks}
            ),
            manifest_rows=self.manifest_rows,
            dock_params=self.dock_params,
            tool_versions=self.tool_versions,
        )

    def identity(self) -> str:
        """A digest of the planned dock set, for the selection cache key.

        Counting poses is not enough: a different library with the same number
        of fragments, or the same library docked with other parameters, must
        not reuse a selection computed from different poses.
        """
        from spolia.core.hashing import digest

        return digest(
            "dockset.v1",
            self.library,
            sorted(self.dock_keys),
            self.dock_params,
            self.tool_versions,
        )


def in_shard(dock_key: str, shard: str | None) -> bool:
    """Stable hash partition, so shards never overlap and together cover all."""
    if not shard:
        return True
    from spolia.core.hashing import derive_seed

    index, _, count = shard.partition("/")
    return derive_seed("shard.v1", dock_key, bits=31) % int(count) == int(index)


def resolve_library(cfg: SpoliaConfig) -> str:
    """The library name ``dock`` and ``select`` operate on."""
    name = cfg.dock.library
    return name if name != "default" else cfg.library_import.name


def dock_params_for(cfg: SpoliaConfig) -> dict[str, object]:
    params: dict[str, object] = {k: getattr(cfg.dock, k) for k in KEY_PARAMS}
    params["seed"] = cfg.project.seed
    if cfg.dock.score_fn == "consensus":
        params["consensus_version"] = 2  # every stored mode is rescored
    return params


def plan_docks(
    cfg: SpoliaConfig,
    wd: Workdir,
    *,
    receptor_key: str,
    box_key: str,
    library: str | None = None,
) -> DockPlan:
    """Enumerate the docks implied by the manifest and the dock parameters.

    Raises the same errors ``dock run`` raised inline, so callers keep their
    actionable hints.
    """
    from spolia.chem import manifest as manifest_mod
    from spolia.chem.preparer import prep_params
    from spolia.core.errors import LibraryNotPrepared, StageNotReady
    from spolia.core.hashing import dock_key as make_dock_key
    from spolia.core.hashing import ligand_key
    from spolia.core.provenance import key_tool_versions

    name = library or resolve_library(cfg)
    manifest_path = wd.library_manifest(name)
    if not manifest_path.is_file():
        raise StageNotReady(
            f"Library {name!r} has not been imported.",
            details={
                "library": name,
                "required_command": f"spolia library import --name {name} --json",
            },
            hint=f"Run: spolia library import --input <file.sdf> --name {name} --json",
        )
    entries = list(manifest_mod.read_manifest(manifest_path))
    if not entries:
        raise LibraryNotPrepared(
            f"Library {name!r} has an empty manifest.",
            details={"library": name},
        )

    tool_versions = key_tool_versions(ignore=cfg.project.ignore_tool_versions)
    lprep = prep_params(cfg.library_prepare)
    dock_params = dock_params_for(cfg)

    docks: list[PlannedDock] = []
    unprepared: list[str] = []
    for entry in manifest_mod.work_entries(entries):
        lk = ligand_key(
            inchikey=entry.fragment_id, prep_params=lprep, tool_versions=tool_versions
        )
        pdbqt = wd.ligand_pdbqt(lk)
        prepared = pdbqt.is_file()
        if not prepared:
            unprepared.append(entry.fragment_id)
        docks.append(
            PlannedDock(
                fragment_id=entry.fragment_id,
                ligand_key=lk,
                dock_key=make_dock_key(
                    receptor_key=receptor_key,
                    box_key=box_key,
                    ligand_key=lk,
                    dock_params=dock_params,
                    tool_versions=tool_versions,
                ),
                pdbqt=pdbqt,
                prepared=prepared,
            )
        )
    return DockPlan(
        library=name,
        docks=tuple(docks),
        unprepared=tuple(unprepared),
        manifest_rows=len(entries),
        dock_params=dock_params,
        tool_versions=tool_versions,
    )
