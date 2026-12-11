# Drug-name and target-pathway annotation sources

These are cached raw annotations used for drug-class analysis. They contain names, targets, and pathway labels; model performance is calculated from the current rebuild's prediction files.

| File | Source and role |
|---|---|
| [GDSC2_drug_names.csv](GDSC2_drug_names.csv) | Drug IDs and original names extracted from the pinned [GDSC2 archive](https://zenodo.org/records/21805736/files/GDSC2.zip) |
| [sanger_compounds.csv](sanger_compounds.csv) | Official [Sanger screened-compounds release 8.4](https://ftp.sanger.ac.uk/pub/project/cancerrxgene/releases/current_release/screened_compounds_rel_8.4.csv), including primary names, synonyms, targets, and target pathways |
| [sources.json](sources.json) | Original retrieval date **2026-11-28**, source URLs, byte counts, and SHA256 hashes; cached copies were verified against these hashes |

The frozen structure audit links each study drug to its original GDSC2 name. Matching normalizes letter case and punctuation, prefers primary names, then checks exact normalized synonyms. A pathway is assigned only when the candidate annotations agree on one nonempty pathway; multiple pathways remain `Unmapped`.

The current mapping yields **237 unique pathway assignments**, **7 ambiguous pathways**, and **2 unmatched drugs**. Broad labels such as `Other` and `Unclassified` remain in CSV tables. Primary class comparisons require an informative pathway and at least three eligible matched drugs.

Regenerate the mapping and results with [analyze_transfer.py](../scripts/analyze_transfer.py). The frozen `data/shared_data_v1/` package is read without modification.
