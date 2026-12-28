"""Configuration models.

One pydantic model per stage, mirrored by the TOML layout. These models are the
single source of truth for defaults, ranges and help text, and they feed both
validation and ``spolia schema``.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

#: Only the python bindings dock. A 'binary' value was accepted for a while
#: and silently used the bindings anyway, which meant --engine binary could
#: not work in an environment that had only the vina executable.
Engine = Literal["bindings"]
Mode = Literal["link", "merge"]
Sampler = Literal["auto", "bruteforce", "tpe", "random"]
ScoreFn = Literal["vina", "vinardo", "consensus"]
Subpockets = Literal["receptor", "poses", "file"]
ClashMode = Literal["hard", "soft"]
Linkable = Literal["off", "soft", "hard"]


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class ProjectConfig(_Base):
    name: str = "spolia-project"
    workdir: str = "."
    seed: int = Field(42, ge=0)
    jobs: int = Field(0, ge=0, description="0 = auto (cgroup-aware)")
    ignore_tool_versions: bool = Field(
        False,
        description=(
            "Exclude rdkit/meeko/gemmi/vina/optuna versions from cache keys so a dependency "
            "upgrade does not orphan an expensive docking cache. Adds a "
            "permanent TOOL_VERSION_MISMATCH warning."
        ),
    )


class LibraryImportConfig(_Base):
    input: list[str] = Field(default_factory=list)
    name: str = "default"
    format: Literal["auto", "sdf", "sdf-gz", "smiles-csv", "smi"] = "auto"
    smiles_column: str = "smiles"
    id_column: str | None = None
    id_property: str | None = None
    max_records: int = Field(0, ge=0)
    sample: int = Field(0, ge=0)
    standardize: bool = True
    desalt: bool = True
    neutralize: bool = Field(
        True,
        description="Neutralize where possible. No pH-dependent protonation is performed.",
    )
    remove_stereo: bool = False
    dedupe_by: Literal["inchikey", "inchikey-skeleton", "smiles", "none"] = "inchikey"
    rule_of_three: bool = True
    mw_min: float = Field(100.0, ge=0)
    mw_max: float = Field(300.0, gt=0)
    logp_max: float = 3.0
    hbd_max: int = Field(3, ge=0)
    hba_max: int = Field(3, ge=0)
    rotb_max: int = Field(3, ge=0)
    tpsa_max: float = Field(60.0, gt=0)
    heavy_atoms_min: int = Field(8, ge=1)
    heavy_atoms_max: int = Field(22, ge=1)
    allow_elements: list[str] = Field(
        default_factory=lambda: ["H", "C", "N", "O", "F", "S", "Cl", "Br", "I"]
    )
    max_abs_charge: int = Field(1, ge=0)
    pains: bool = False
    keep_rejects: bool = True

    @model_validator(mode="after")
    def _ranges_are_ordered(self) -> LibraryImportConfig:
        if self.mw_min > self.mw_max:
            raise ValueError("mw_min must not exceed mw_max")
        if self.heavy_atoms_min > self.heavy_atoms_max:
            raise ValueError("heavy_atoms_min must not exceed heavy_atoms_max")
        return self


class LibraryPrepareConfig(_Base):
    name: str = "default"
    etkdg_version: Literal[1, 2, 3] = 3
    embed_max_iters: int = Field(400, ge=1)
    forcefield: Literal["mmff94", "mmff94s", "uff", "none"] = "mmff94s"
    ff_max_iters: int = Field(500, ge=0)
    add_hydrogens: bool = True
    rigid_macrocycles: bool = False
    merge_nonpolar_hydrogens: bool = True
    timeout_per_ligand: float = Field(60.0, gt=0)
    on_error: Literal["skip", "fail"] = "skip"
    max_failure_rate: float = Field(0.25, ge=0, le=1)


class BoxConfig(_Base):
    """The docking box. Always supplied by a human; spolia never infers it."""

    center_x: float | None = None
    center_y: float | None = None
    center_z: float | None = None
    size_x: float | None = Field(None, gt=0)
    size_y: float | None = Field(None, gt=0)
    size_z: float | None = Field(None, gt=0)

    @property
    def is_complete(self) -> bool:
        return all(
            v is not None
            for v in (
                self.center_x,
                self.center_y,
                self.center_z,
                self.size_x,
                self.size_y,
                self.size_z,
            )
        )

    @property
    def missing(self) -> list[str]:
        names = ("center_x", "center_y", "center_z", "size_x", "size_y", "size_z")
        return [n for n in names if getattr(self, n) is None]

    @property
    def center(self) -> tuple[float, float, float]:
        return (float(self.center_x), float(self.center_y), float(self.center_z))  # type: ignore[arg-type]

    @property
    def size(self) -> tuple[float, float, float]:
        return (float(self.size_x), float(self.size_y), float(self.size_z))  # type: ignore[arg-type]


class ReceptorConfig(_Base):
    pdb: str | None = None
    name: str | None = None
    chain: list[str] = Field(default_factory=list)
    keep_waters: bool = False
    keep_hetero: list[str] = Field(default_factory=list)
    altloc: Literal["first", "A", "B", "none"] = "first"
    model: int = Field(1, ge=1)
    charge_model: Literal["gasteiger", "zero", "read"] = "gasteiger"
    delete_residues: list[str] = Field(default_factory=list)
    delete_bad_res: bool = Field(
        False,
        description=(
            "Delete residues Meeko cannot match to a template instead of "
            "failing (Meeko's -x). Note: Meeko's --allow_bad_res is a hidden "
            "no-op alias and does not do this."
        ),
    )
    delete_bad_res_outside_box: float | None = Field(
        None,
        gt=0,
        description=(
            "Delete unmatched residues whose centre of mass is more than this "
            "many Angstrom outside the box, while still failing on unmatched "
            "residues near it. Safer than delete_bad_res for a truncated "
            "structure."
        ),
    )
    add_templates: list[str] = Field(
        default_factory=list,
        description=(
            "Extra residue templates for Meeko, as a JSON path or "
            "'RESNAME:file.sdf'. The only way to parameterize a modified or "
            "mid-chain non-standard residue rather than deleting it."
        ),
    )
    box: BoxConfig = Field(default_factory=BoxConfig)


class DockConfig(_Base):
    receptor: str | None = None
    library: str = "default"
    engine: Engine = "bindings"
    score_fn: ScoreFn = Field(
        "vina",
        description=(
            "Consensus rescores fixed Vina poses with Vinardo, excludes repulsive "
            "poses and averages the two quality percentile ranks before shortlisting."
        ),
    )
    exhaustiveness: int = Field(
        16,
        ge=1,
        le=512,
        description=(
            "16, measured rather than assumed: across 8 probe fragments, "
            "exhaustiveness 32 improved the best score by a mean of 0.001 "
            "kcal/mol (worst case 0.006) over exhaustiveness 8 while costing "
            "3.9x the compute -- two orders of magnitude below the 0.5 kcal/mol "
            "threshold at which a difference could mean anything. 16 keeps a 2x "
            "margin for flexible fragments. See docs/benchmarks.md."
        ),
    )
    num_modes: int = Field(
        20,
        ge=1,
        le=100,
        description=(
            "20, not Vina's default 9: the default truncates by energy and "
            "discards alternative-site poses the coverage objective needs."
        ),
    )
    energy_range: float = Field(5.0, gt=0, description="5.0, not Vina's default 3.0.")
    min_rmsd: float = Field(1.0, gt=0)
    cpu_per_dock: int = Field(
        1,
        ge=1,
        le=1,
        description=(
            "Pinned to 1: Vina with cpu>1 is not bit-reproducible even with a "
            "fixed seed. Parallelism is at the process level."
        ),
    )
    store_poses: Literal["best", "all", "none"] = "all"
    compress_poses: bool = Field(
        True, description="Compress newly stored coordinates with Zstandard."
    )
    timeout_per_dock: float = Field(300.0, gt=0)
    retries: int = Field(1, ge=0, description="Additional attempts per failed dock.")
    on_error: Literal["skip", "fail"] = "skip"
    max_failures: int = Field(
        0,
        ge=0,
        description="Maximum terminal failures before exit 10. Zero disables this limit.",
    )
    max_failure_rate: float = Field(0.25, ge=0, le=1)
    resume: bool = True
    checkpoint_every: int = Field(200, ge=1)
    max_fragments: int = Field(0, ge=0)
    shard: str | None = Field(
        None,
        pattern=r"^\d+/\d+$",
        description=(
            "Process shard I/N: a stable hash partition of the ligands, so "
            "shards never overlap and together cover everything. 0 <= I < N "
            "and N >= 1."
        ),
    )

    @model_validator(mode="after")
    def _shard_is_a_usable_partition(self) -> DockConfig:
        """``I/N`` has to describe a partition, not just look like one.

        The pattern alone accepted 0/0, which reached the partition
        arithmetic and divided by zero -- an INTERNAL error out of
        ``spolia status``, which is supposed to survive any workdir. A bad
        value is a configuration mistake, so it is reported as one, from
        every command that reads the config.
        """
        if self.shard is None:
            return self
        index, _, count = self.shard.partition("/")
        i, n = int(index), int(count)
        if n < 1:
            raise ValueError(
                f"shard count must be at least 1, got {self.shard!r}; "
                "use I/N with N >= 1, or omit --shard"
            )
        if i >= n:
            raise ValueError(
                f"shard index must be below the count, got {self.shard!r}; "
                f"valid indices for {n} shard(s) are 0..{n - 1}"
            )
        return self


class ScoreConfig(_Base):
    """Weights of the set objective. Hashed into ``select_key``."""

    le_blend: float = Field(
        0.5,
        ge=0,
        le=1,
        description=(
            "lambda in q = (-a)[(1-l) + l*H_ref/H]. 0 = raw affinity, 1 = pure "
            "ligand efficiency. 0.5 bounds size bias without handing the result "
            "to Vina's discrimination floor."
        ),
    )
    heavy_atom_ref: int = Field(16, ge=1, description="H_ref: median Enamine fragment.")
    overlap_penalty: float = Field(4.0, ge=0, description="w_c, soft clash mode only.")
    subpocket_weight: float = Field(1.5, ge=0, description="w_s")
    link_weight: float = Field(1.0, ge=0, description="w_l")
    merge_bonus: float = Field(0.75, ge=0, description="w_m, merge mode only.")
    voxel_coverage_weight: float = Field(
        0.0,
        ge=0,
        description=(
            "w_v. Zero by default: under a hard non-overlap constraint the voxel "
            "union degenerates into total fragment volume, which reintroduces "
            "the size bias that le_blend removes. Reported, not optimized."
        ),
    )


class ConstraintConfig(_Base):
    clash_cutoff: float = Field(
        3.0,
        gt=0,
        description=(
            "d_c in Angstrom. 3.0 means genuine interpenetration; 4.0 would "
            "penalize the 3.4-4.5 A contacts you want between linkable fragments."
        ),
    )
    max_clashes: int = Field(2, ge=0, description="n_clash >= this+1 is forbidden.")
    contact_lo: float = Field(3.0, gt=0)
    contact_hi: float = Field(4.5, gt=0)
    min_contacts_for_merge: int = Field(4, ge=1)
    min_centroid_dist: float = Field(
        3.5,
        ge=0,
        description="Redundant once clash checking is on; kept as a readable guard.",
    )
    max_affinity: float = Field(-4.5, description="H1: reject poses weaker than this.")
    min_in_pocket_frac: float = Field(0.8, ge=0, le=1, description="H2")
    subpocket_exclusive: bool = True
    clash_mode: ClashMode = "hard"
    linkable: Linkable = "soft"
    max_linked_hac: int = Field(
        0, ge=0, description="0 = off, but the implied size is always reported."
    )

    @model_validator(mode="after")
    def _contact_band_is_ordered(self) -> ConstraintConfig:
        if self.contact_lo >= self.contact_hi:
            raise ValueError("contact_lo must be less than contact_hi")
        return self


class SelectConfig(_Base):
    set_size: int = Field(3, ge=2, le=8)
    mode: Mode = "link"
    sampler: Sampler = Field(
        "auto",
        description=(
            "Optuna sampler. 'auto' computes the encoded space size and picks "
            "'bruteforce' when it fits --bruteforce-budget, which proves "
            "optimality within the shortlist, else 'tpe'."
        ),
    )
    bruteforce_budget: int = Field(
        150_000,
        ge=1,
        description=(
            "Trials below which 'auto' chooses exhaustive search over a "
            "surrogate. Exhaustive search is the only route to a proof."
        ),
    )
    compare: bool = Field(
        False,
        description=(
            "Compare TPE and random search on the same shortlist with equal trial budgets."
        ),
    )
    trials: int = Field(2000, ge=1)
    n_startup_trials: int = Field(100, ge=1)
    shortlist_size: int = Field(512, ge=8, le=8192)
    per_subpocket: int = Field(
        16,
        ge=1,
        description=(
            "Maximum poses per sub-pocket. Smaller shortlists make it more "
            "likely that the search fits --bruteforce-budget."
        ),
    )
    max_poses_per_fragment: int = Field(3, ge=1)
    top_k: int = Field(30, ge=1, description="Never report a single winning set.")
    diversity_jaccard: float = Field(0.5, ge=0, le=1)
    subpockets: Subpockets = "receptor"
    subpockets_file: str | None = None
    voxel_spacing: float = Field(1.0, gt=0)
    min_blocked_rays: int = Field(
        20,
        ge=1,
        le=26,
        description="Minimum blocked directions out of 26 for a cavity voxel.",
    )
    max_pockets: int = Field(
        8, ge=1, description="Maximum number of receptor-derived sub-pockets."
    )
    score: ScoreConfig = Field(default_factory=ScoreConfig)
    constraints: ConstraintConfig = Field(default_factory=ConstraintConfig)


ReportFormat = Literal["json", "md", "html", "csv", "sdf", "pdb-complex"]


def _default_report_formats() -> list[ReportFormat]:
    return ["json", "md"]


class ReportConfig(_Base):
    format: list[ReportFormat] = Field(default_factory=_default_report_formats)
    top_k: int = Field(10, ge=1)
    include_poses: bool = True
    embed_images: bool = True
    title: str | None = None


class SpoliaConfig(_Base):
    """The whole resolved configuration."""

    schema_version: Annotated[str, Field(pattern=r"^\d+$")] = "1"
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    library_import: LibraryImportConfig = Field(default_factory=LibraryImportConfig)
    library_prepare: LibraryPrepareConfig = Field(default_factory=LibraryPrepareConfig)
    receptor: ReceptorConfig = Field(default_factory=ReceptorConfig)
    dock: DockConfig = Field(default_factory=DockConfig)
    select: SelectConfig = Field(default_factory=SelectConfig)
    report: ReportConfig = Field(default_factory=ReportConfig)


#: TOML section name -> dotted model path. Used by the loader and by `config show`.
TOML_SECTIONS: dict[str, str] = {
    "project": "project",
    "library.import": "library_import",
    "library.prepare": "library_prepare",
    "receptor": "receptor",
    "receptor.box": "receptor.box",
    "dock": "dock",
    "select": "select",
    "select.score": "select.score",
    "select.constraints": "select.constraints",
    "report": "report",
}
