# Test fixtures

Hand-written molecules, deliberately **not** Enamine data: spolia ships no
licensed fragment library. Each entry exercises a different code path.

| id | what it is | path exercised |
|---|---|---|
| FRAG-001 | indole, neutral aromatic | passes every filter |
| FRAG-002 | p-toluidine hydrochloride | desalting (survives filtering) |
| FRAG-003 | protonated N-methylbenzylamine | neutralization |
| FRAG-004 | stearic acid | Rule-of-Three rejection (logP, rotatable bonds) |
| FRAG-005 | not a valid SMILES | parse-failure path |
