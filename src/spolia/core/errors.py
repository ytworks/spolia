"""Structured errors.

Every failure an agent can encounter is a :class:`SpoliaError` subclass carrying
a stable ``code``, an :class:`~spolia.core.exitcodes.Exit`, and a ``hint`` that
names a literally runnable command wherever one exists. The hint is the part
agents act on, so it is mandatory and non-empty (enforced by tests).
"""

from __future__ import annotations

from typing import Any

from spolia.core.exitcodes import Exit

#: Populated by ``__init_subclass__``; consumed by ``spolia schema`` and docs.
REGISTRY: dict[str, type[SpoliaError]] = {}


class SpoliaError(Exception):
    """Base class for every expected failure.

    Subclasses set ``code``, ``exit_code`` and ``hint_template``. Unexpected
    exceptions are *not* SpoliaErrors: the CLI boundary maps those to
    ``Exit.INTERNAL`` so a bug never masquerades as a handled condition.
    """

    code: str = "INTERNAL"
    exit_code: Exit = Exit.INTERNAL
    #: Shown in ``spolia schema``; instances may refine it via ``hint``.
    hint_template: str = ""
    retryable: bool = False

    def __init_subclass__(cls, **kw: Any) -> None:
        super().__init_subclass__(**kw)
        if cls.code in REGISTRY and REGISTRY[cls.code] is not cls:
            raise RuntimeError(f"duplicate spolia error code: {cls.code}")
        REGISTRY[cls.code] = cls

    def __init__(
        self,
        message: str,
        *,
        hint: str | None = None,
        details: dict[str, Any] | None = None,
        retry_after_s: float | None = None,
        caused_by: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint or self.hint_template
        self.details = details or {}
        self.retry_after_s = retry_after_s
        self.caused_by = caused_by

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "hint": self.hint,
            "retryable": self.retryable,
            "retry_after_s": self.retry_after_s,
            "details": self.details,
            "caused_by": self.caused_by,
            "docs_url": (
                "https://github.com/ytworks/spolia/blob/main/docs/errors.md#"
                + self.code.lower()
            ),
        }


# --- usage (exit 2) ---------------------------------------------------------


class IncompleteCommand(SpoliaError):
    code = "INCOMPLETE_COMMAND"
    exit_code = Exit.USAGE
    hint_template = (
        "Append one of the verbs listed in details.available_verbs, e.g. "
        "`spolia dock run --json`. Discover the full tree with: spolia schema --json"
    )


class UnknownOption(SpoliaError):
    code = "UNKNOWN_OPTION"
    exit_code = Exit.USAGE
    hint_template = (
        "Use a flag from details.did_you_mean, or list every valid flag with: "
        "spolia schema --command '<group> <verb>' --json"
    )


class InvalidArgument(SpoliaError):
    code = "INVALID_ARGUMENT"
    exit_code = Exit.USAGE
    hint_template = (
        "Correct the value named in details.violations. Allowed ranges are in: "
        "spolia schema --json"
    )


# --- config (exit 3) --------------------------------------------------------


class ConfigNotFound(SpoliaError):
    code = "CONFIG_NOT_FOUND"
    exit_code = Exit.CONFIG
    hint_template = (
        "Create one with: spolia config init --json  (or pass --config <path>, "
        "or pipe JSON with --config -)"
    )


class ConfigInvalid(SpoliaError):
    code = "CONFIG_INVALID"
    exit_code = Exit.CONFIG
    hint_template = (
        "Fix the keys listed in details.violations, then re-check with: "
        "spolia config validate --json"
    )


# --- input data (exit 4) ----------------------------------------------------


class LibrarySourceMissing(SpoliaError):
    code = "LIBRARY_SOURCE_MISSING"
    exit_code = Exit.INPUT_DATA
    hint_template = (
        "Ask the human for the path to a downloaded Enamine fragment SD file, "
        "then pass it as --input <path>. Enamine publishes its fragment "
        "libraries at https://enamine.net/fragments ; do NOT attempt to "
        "download it yourself -- fetching it unattended yields an HTML page "
        "saved as .sdf. Ask them: 'Which Enamine fragment SD file should I use, "
        "and where is it on this machine?'"
    )


class InputUnreadable(SpoliaError):
    code = "INPUT_UNREADABLE"
    exit_code = Exit.INPUT_DATA
    hint_template = (
        "Check the path and permissions in details.path. Ask the human for a "
        "readable file if it is missing."
    )


class InputFormatInvalid(SpoliaError):
    code = "INPUT_FORMAT_INVALID"
    exit_code = Exit.INPUT_DATA
    hint_template = (
        "Pass the correct --format, or ask the human for a file in a supported "
        "format (details.supported lists them)."
    )


class ReceptorTemplateMismatch(SpoliaError):
    code = "RECEPTOR_TEMPLATE_MISMATCH"
    exit_code = Exit.INPUT_DATA
    hint_template = (
        "Meeko could not match the residues in details.bad_residues. In order "
        "of preference: `--delete-residue <CHAIN:RESNUM>` drops exactly the "
        "residues you name; `--delete-bad-res-outside-box <A>` drops unmatched "
        "residues that far outside the box while still failing on ones near "
        "it; `--delete-bad-res` drops every unmatched residue, including ones "
        "lining the pocket, so use it last. Also consider `--altloc A` if the "
        "entry has alternate locations. Ask the human which is right for this "
        "structure before deleting anything near the binding site."
    )


# --- precondition (exit 5) --------------------------------------------------


class BoxRequired(SpoliaError):
    code = "BOX_REQUIRED"
    exit_code = Exit.PRECONDITION
    hint_template = (
        "Ask the human for the docking box and pass it as "
        "--center-x/--center-y/--center-z and --size-x/--size-y/--size-z. "
        "Do NOT infer or invent these numbers from the PDB: spolia deliberately "
        "has no pocket detection. Ask them: 'What box center (x, y, z) and size "
        "should I dock into for this target?'"
    )


class StageNotReady(SpoliaError):
    code = "STAGE_NOT_READY"
    exit_code = Exit.PRECONDITION
    hint_template = (
        "Run the command in details.required_command first, or inspect project "
        "state with: spolia status --json"
    )


class ReceptorNotPrepared(SpoliaError):
    code = "RECEPTOR_NOT_PREPARED"
    exit_code = Exit.PRECONDITION
    hint_template = (
        "Run: spolia receptor prepare --pdb <receptor.pdb> --center-x <X> "
        "--center-y <Y> --center-z <Z> --size-x <A> --size-y <B> --size-z <C> --json"
    )


class LibraryNotPrepared(SpoliaError):
    code = "LIBRARY_NOT_PREPARED"
    exit_code = Exit.PRECONDITION
    hint_template = (
        "Run: spolia library prepare --library <name> --json  (list imported "
        "libraries with: spolia library ls --json)"
    )


class PosesNotCached(SpoliaError):
    code = "POSES_NOT_CACHED"
    exit_code = Exit.PRECONDITION
    hint_template = "Run: spolia dock run --json"


class ReceptorAmbiguous(SpoliaError):
    code = "RECEPTOR_AMBIGUOUS"
    exit_code = Exit.PRECONDITION
    hint_template = (
        "More than one prepared receptor exists. Pass --receptor <name> using a "
        "name from details.available."
    )


# --- external tool (exit 6) -------------------------------------------------


class DependencyMissing(SpoliaError):
    code = "DEPENDENCY_MISSING"
    exit_code = Exit.EXTERNAL_TOOL
    hint_template = (
        "Install the extra named in details.extra (e.g. "
        "`pip install 'spolia[chem]'`), or use the spolia container which "
        "bundles every scientific dependency. Diagnose with: spolia doctor --json"
    )


class ExternalToolFailed(SpoliaError):
    code = "EXTERNAL_TOOL_FAILED"
    exit_code = Exit.EXTERNAL_TOOL
    hint_template = (
        "Inspect details.stderr, then verify the environment with: spolia doctor --json"
    )


# --- no results (exit 7) ----------------------------------------------------


class NoFragmentsKept(SpoliaError):
    code = "NO_FRAGMENTS_KEPT"
    exit_code = Exit.NO_RESULTS
    hint_template = (
        "Every input molecule was filtered out. details.filtered_out_by shows "
        "which rule removed how many. Relax that rule (e.g. --mw-max, "
        "--heavy-atoms-max) or pass --no-rule-of-three."
    )


class NoFeasibleSet(SpoliaError):
    code = "NO_FEASIBLE_SET"
    exit_code = Exit.NO_RESULTS
    hint_template = (
        "No set of --set-size poses satisfies the hard constraints; "
        "when known, details.max_feasible_k gives the upper limit. Lower --set-size to "
        "that value, or relax with --clash-mode soft, --no-subpocket-exclusive, "
        "or a larger --shortlist-size."
    )


class NoMatchingPoses(SpoliaError):
    code = "NO_MATCHING_POSES"
    exit_code = Exit.NO_RESULTS
    hint_template = (
        "The filter matched no cached pose. Check the ids and the mode index "
        "against `spolia dock ls --json`; fragment_id is the standardized "
        "InChIKey, and --mode-index counts from 0."
    )


class NoSubpockets(SpoliaError):
    code = "NO_SUBPOCKETS"
    exit_code = Exit.NO_RESULTS
    hint_template = (
        "Ask the human to verify the box with spolia receptor ls --json. "
        "To supply regions explicitly, run spolia select run "
        "--subpockets file --subpockets-file <spheres.json> --json "
        "with voxel_coverage_weight set to zero."
    )


class NoPosesInPocket(SpoliaError):
    code = "NO_POSES_IN_POCKET"
    exit_code = Exit.NO_RESULTS
    hint_template = (
        "No pose kept >=--min-in-pocket-frac of its heavy atoms inside the box. "
        "The box may be off-target or too small: ask the human to confirm the "
        "box center and size."
    )


# --- runtime (exit 8-13) ----------------------------------------------------


class CommandTimeout(SpoliaError):
    code = "COMMAND_TIMEOUT"
    exit_code = Exit.TIMEOUT
    retryable = True
    hint_template = (
        "Raise --timeout, or split the work into bounded calls with "
        "--shard I/N. Progress is checkpointed, so re-running resumes."
    )


class Cancelled(SpoliaError):
    code = "CANCELLED"
    exit_code = Exit.CANCELLED
    retryable = True
    hint_template = (
        "State was flushed to the workdir, so no work was lost. Re-run the "
        "same command to resume; confirm what completed with: spolia status --json"
    )


class PartialFailure(SpoliaError):
    code = "PARTIAL_FAILURE"
    exit_code = Exit.PARTIAL
    retryable = True
    hint_template = (
        "Item failures exceeded --max-failure-rate. Inspect them with "
        "`spolia dock ls --status failed --json`, then retry just those with "
        "`spolia dock run --resume --json`, or accept the result with "
        "--ignore-failures."
    )


class InsufficientResources(SpoliaError):
    code = "INSUFFICIENT_RESOURCES"
    exit_code = Exit.RESOURCES
    hint_template = (
        "Free disk space, or lower --jobs. Check headroom with: spolia doctor --json"
    )


class WorkdirLocked(SpoliaError):
    code = "WORKDIR_LOCKED"
    exit_code = Exit.LOCKED
    retryable = True
    hint_template = (
        "Another spolia process holds the lock (details.pid/host/command). Poll "
        "`spolia status --json` and retry when it clears."
    )


class SchemaVersionUnsupported(SpoliaError):
    code = "SCHEMA_VERSION_UNSUPPORTED"
    exit_code = Exit.SCHEMA_MISMATCH
    hint_template = (
        "This build supports the versions in details.supported. Request one of "
        "those via --schema-version, or upgrade spolia."
    )


class WorkdirVersionMismatch(SpoliaError):
    code = "WORKDIR_VERSION_MISMATCH"
    exit_code = Exit.SCHEMA_MISMATCH
    hint_template = "Run: spolia cache migrate --json"


class WorkdirDatabaseCorrupt(SpoliaError):
    code = "WORKDIR_DATABASE_CORRUPT"
    exit_code = Exit.SCHEMA_MISMATCH
    hint_template = (
        "The file at details.path is not a readable SQLite database. Move it "
        "aside and re-run the stage to rebuild it -- the poses are "
        "recomputable -- or point --workdir at another directory. Inspect "
        "first with: spolia status --json"
    )


class DestructiveConfirmationRequired(SpoliaError):
    code = "DESTRUCTIVE_CONFIRMATION_REQUIRED"
    exit_code = Exit.USAGE
    hint_template = (
        "This would discard details.invalidated_count cached results. Re-run "
        "with --yes if that is genuinely intended; otherwise inspect state "
        "first with `spolia status --json` -- --force cannot be undone."
    )
