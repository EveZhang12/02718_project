# Cross Screen Generalization of Cancer Drug Response Models

This project uses gene expression and drug structure to predict how sensitive a cancer cell line is to a drug. We develop models on GDSC2 and evaluate their performance on the independent CTRPv2 drug-response screen.

## Research questions

- Do learned molecular graph representations outperform fixed molecular fingerprints?
- How well do models trained on GDSC2 generalize to the independent CTRPv2 screen?
- Does gene expression improve prediction beyond drug structure and a drug's average response?

## Prediction task

Each sample is a cell-line and drug pair.

- **Inputs:** baseline gene expression and drug structure.
- **Target:** ln(IC50 / 1 micromolar), where lower values indicate greater sensitivity.
- **Task type:** regression.

## Data

- **GDSC2:** training, validation, and internal testing.
- **CTRPv2:** external evaluation.

The GDSC2 splits are separated by cell line. Gene selection and scaling are fitted on the training cells.

## Four-model comparison

| Model | Inputs | Approach |
|---|---|---|
| Model 1a: Ridge regression | Gene expression and Morgan fingerprints | Regularized linear regression |
| Model 1b: XGBoost | Gene expression and Morgan fingerprints | Gradient-boosted decision trees |
| Model 2: Fingerprint MLP | Gene expression and Morgan fingerprints | Separate expression and fingerprint encoders followed by nonlinear fusion |
| Model 3: Molecular GNN | Gene expression and molecular graphs | A graph encoder for drug atoms and bonds combined with an expression encoder |

The four models use the same cell-line splits and expression inputs. The MLP and GNN use the same expression-encoder and prediction-head architectures.

## Baselines and comparison roles

- **Drug-mean baseline:** predict each drug's mean log IC50 calculated from GDSC2 training responses. All cells receive the same prediction for a given drug. This is the simplest reference and is additional to the four models.
- **Ridge regression:** the linear machine-learning baseline using gene expression and Morgan fingerprints.
- **XGBoost:** the nonlinear tree-based baseline using the same expression and fingerprint inputs.
- **MLP and GNN:** the neural models evaluated against these baselines and against each other.

The drug-mean comparison measures improvement beyond average drug response. Comparing against Ridge and XGBoost tests whether the neural models improve on conventional linear and nonlinear models. Drug-only and shuffled-expression controls separately assess the contribution of cellular expression.

We will compare the models using per-drug RMSE and Spearman correlation, with confidence intervals and paired comparisons.

## Planned analyses

- **Expression contribution:** compare the full MLP with drug-only and shuffled-expression controls.
- **Stability across runs:** evaluate XGBoost, MLP, and GNN over three random seeds.
- **Drug-class transfer:** compare performance changes across drug classes.
- **Matched-pair transfer:** compare the same cell-drug pairs across screens and examine response shifts and within-drug ranking.

## Project steps

- [x] Define the prediction task and research questions.
- [ ] Explore the datasets and document their columns.
- [ ] Prepare model inputs and inspect the cell-line splits.
- [ ] Implement the drug-mean control, ridge regression, and XGBoost.
- [ ] Build and evaluate the fingerprint MLP.
- [ ] Build the molecular GNN and compare all four models.
- [ ] Run external evaluation and the planned analyses.
- [ ] Investigate a focused model improvement.
- [ ] Write the final report.
