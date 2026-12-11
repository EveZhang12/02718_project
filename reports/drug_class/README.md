# Drug-class performance and cross-screen transfer

We group drugs by **Sanger target pathway** to examine which observed classes transfer with greater error. The [annotation source guide](../../metadata/README.md) gives the source files, original retrieval date, checksums, and exact name-matching rules.

## Annotation coverage and reporting

Of 246 study drugs, **237 receive a unique pathway assignment**, **7 have ambiguous pathway matches**, and **2 are unmatched**. Ambiguous and unmatched entries retain `Unmapped`. Broad categories `Other` and `Unclassified` remain in tables.

There are two complementary outputs:

1. **Complete-group performance:** class-level summaries of the existing GDSC2 test, CTRPv2 held-out shared, and CTRPv2 naturally new panels, retaining the usual 50-training-cell / 30-evaluation-cell rule. Each group's drugs and cells may differ.
2. **Matched-class transfer:** direct screen comparisons using the 41-drug, 2,298-pair common panel. Each drug has exactly the same evaluated cells in both screens. Classes are displayed in the primary figure when they contain at least **three eligible matched drugs** and have an informative pathway label.

The five displayed classes contain **21 of the 41 eligible matched drugs**. Smaller and broad/unmapped groups remain available in CSV files. The three-drug display minimum reduces reliance on a single compound; these classes still contain only **3-5 drugs**.

## Matched-class RMSE changes

Changes are **CTRPv2 minus GDSC2 macro RMSE**, averaging drugs equally within each class. Positive values mean higher external error.

| Class | Drugs | Ridge | XGBoost | MLP | GNN |
|---|---:|---:|---:|---:|---:|
| Apoptosis regulation | 3 | 0.2169 | 0.3075 +/- 0.0049 | 0.3332 +/- 0.0424 | 0.2629 +/- 0.0276 |
| Cell cycle | 4 | 0.5020 | 0.5063 +/- 0.0056 | 0.5192 +/- 0.0267 | 0.5143 +/- 0.0061 |
| DNA replication | 5 | 0.3686 | 0.3621 +/- 0.0080 | 0.4221 +/- 0.0077 | 0.4031 +/- 0.0333 |
| PI3K/MTOR signaling | 5 | 0.4435 | 0.5287 +/- 0.0273 | 0.5328 +/- 0.0521 | 0.4521 +/- 0.0536 |
| RTK signaling | 4 | 0.1439 | 0.1451 +/- 0.0038 | 0.1605 +/- 0.0161 | 0.1504 +/- 0.0076 |

Values for XGBoost, MLP, and GNN are mean +/- sample SD across **608, 718, 828**. Ridge has one fit. Drug-mean is retained in the CSV outputs as an additional reference.

![Matched drug-class transfer](matched_class_transfer.png)

All bars are blue, hatches identify models, and gray error bars show seed SD. Fixed-fit paired-cell bootstrap intervals are in [matched_transfer_by_seed.csv](matched_transfer_by_seed.csv).

In this panel, XGBoost's RMSE increase is larger for **PI3K/MTOR signaling** and **Cell cycle** than for **RTK signaling**. This ordering describes these observed drugs and does not establish a general pathway mechanism. The CSV files also contain Spearman changes: XGBoost's Cell cycle and DNA replication rankings improve in CTRPv2 even as their RMSE increases.

## Uncertainty and interpretation

Matched-class confidence intervals use the [matched analysis's paired cell-line bootstrap](../matched_transfer/README.md): **5,000 draws**, seed **718**, keeping a sampled cell's drugs, screens, and model predictions together. Recompute each class's equally weighted mean per-drug RMSE difference in every draw. These intervals condition on the observed class's drugs and the fitted model.

The SD across seeds is reported separately. Complete-group class metrics describe group-specific panels; the matched-class tables provide the direct screen comparison. All classes were annotated from source metadata, independently of model performance.

## Class performance in the three complete evaluation groups

The following XGBoost results provide context for the five displayed pathways, including naturally new cells. Values are macro RMSE mean +/- seed SD, followed by each group's eligible drug count.

| Class | GDSC2 test | CTRPv2 held-out shared | CTRPv2 naturally new |
|---|---:|---:|---:|
| Apoptosis regulation | 1.1400 +/- 0.0179 (10 drugs) | 1.5259 +/- 0.0149 (4 drugs) | 1.7155 +/- 0.0088 (4 drugs) |
| Cell cycle | 0.9768 +/- 0.0154 (8 drugs) | 1.6928 +/- 0.0194 (4 drugs) | 1.6801 +/- 0.0018 (4 drugs) |
| DNA replication | 1.1218 +/- 0.0146 (15 drugs) | 1.9289 +/- 0.0193 (8 drugs) | 1.9420 +/- 0.0101 (8 drugs) |
| PI3K/MTOR signaling | 1.1510 +/- 0.0014 (16 drugs) | 1.6758 +/- 0.0032 (6 drugs) | 1.6345 +/- 0.0032 (6 drugs) |
| RTK signaling | 1.0663 +/- 0.0116 (6 drugs) | 1.3332 +/- 0.0034 (5 drugs) | 1.1862 +/- 0.0100 (5 drugs) |

These group-specific panels contain different drugs and cells. The matched-class analysis above holds the measured combinations fixed for direct screen comparisons. Results for all classes and all models are in [group_summary.csv](group_summary.csv).

## Files and columns

| File | Purpose |
|---|---|
| [drug_annotations.csv](drug_annotations.csv) | All 246 drugs: registry ID/index, original name/IDs, assigned pathway and target, matching status, official Sanger IDs |
| [class_coverage.csv](class_coverage.csv) | Registry drug counts and eligible counts in each complete group and the matched panel; `interpret_matched_class` marks the primary displayed classes |
| [group_metrics_by_seed.csv](group_metrics_by_seed.csv) | Model/seed/group/pathway, eligible drug/pair counts, macro RMSE/Spearman, class display flag |
| [group_summary.csv](group_summary.csv) | Model/group/pathway metric means and sample SD; number of fits and counts. Includes naturally new cells |
| [matched_transfer_by_seed.csv](matched_transfer_by_seed.csv) | Model/seed/pathway and counts; both screens' macro RMSE/Spearman, changes, paired-cell 95% CI for RMSE change, primary-class flag |
| [matched_transfer_summary.csv](matched_transfer_summary.csv) | Class-level means and sample SD across separately evaluated seeds for both screens and their changes; number of fits and counts |
| [matched_class_transfer.png](matched_class_transfer.png) | Four main models' matched-class RMSE changes for the five eligible informative classes |

A blank seed identifies the deterministic drug-mean or Ridge fit. Their seed SD is blank. Drug-mean Spearman is undefined and left blank. `interpret_class` flags depend on the drug count in that table's evaluation context, so the flag can differ between complete-group and matched results.

Regenerate both analyses and figures using `scripts/analyze_transfer.py` and `scripts/plot_transfer_results.py` with the designated project interpreter. The [matched-pair guide](../matched_transfer/README.md) includes commands and the common scoring definition.
