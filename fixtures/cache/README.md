# Recorded pose cache

`poses.sqlite` holds a real AutoDock Vina run of
`fixtures/library/fragments40.smi` (30 fragments survive import) against
`fixtures/receptor/pocket.pdb`, at `--exhaustiveness 16`, seed 42.

**30 docks, 598 poses.** This is what makes `select` and `report`
testable with no docking at all, which matters because they are the parts under
active development. Regenerate with `scripts/record_poses.sh` (needs the
`[chem,vina]` extras; about 15 seconds on 128 cores).

Cache keys depend on tool versions, so a dependency upgrade changes them and
this fixture needs regenerating. Tests therefore read the keys out of the cache
rather than hard-coding them.
