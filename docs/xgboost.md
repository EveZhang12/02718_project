# Understanding XGBoost in this project

## Role in the model comparison

Model 1b is a nonlinear tree-ensemble reference. It receives exactly the same 5,000 expression values and 2,048 Morgan fingerprint bits as Ridge. This comparison asks whether replacing the additive linear predictor with a nonlinear predictor improves response prediction.

| Comparison | What it helps assess |
|---|---|
| Drug mean versus feature-based models | Improvement beyond a drug's average training response |
| Ridge versus XGBoost | The value of this nonlinear tree predictor relative to the additive linear model |
| XGBoost versus fingerprint MLP | Whether the neural fingerprint model improves on a conventional nonlinear method using the same inputs |
| Fingerprint MLP versus molecular GNN | The value of learned graph representations with matched expression-encoder and prediction-head architectures |

A GNN improvement over Ridge alone could reflect nonlinear modeling as well as molecular representation. XGBoost provides a stronger comparison, while the matched MLP-GNN comparison addresses the representation question more directly. A tree model performing as well as a neural model is also an informative result for this dataset.

## Inputs and prediction

For one cell-drug pair, concatenate the expression vector and fingerprint:

```math
z_{c,d} = [x_{c,1},\ldots,x_{c,5000},f_{d,1},\ldots,f_{d,2048}], \qquad \hat y_{c,d}=b+\eta\sum_{t=1}^{T}h_t(z_{c,d}).
```

| Symbol | Meaning |
|---|---|
| $z_{c,d}$ | The 7,048-feature vector for cell $c$ and drug $d$ |
| $b$ | Initial constant prediction, estimated from training targets |
| $h_t$ | Regression tree fitted at boosting round $t$; its leaf gives a numeric correction |
| $\eta$ | Learning rate, fixed at 0.05 |
| $T$ | Number of trees retained at the best validation iteration |
| $\hat y_{c,d}$ | Predicted ln(IC50 / 1 micromolar), lower indicating greater sensitivity |

Here $h_t$ denotes the tree correction before learning-rate shrinkage. XGBoost's stored leaf contributions already include that shrinkage, so model predictions must not be multiplied by the learning rate again.

Each round fits a new tree using the current loss gradients and curvature. Under squared-error regression, the gradients are related to the remaining prediction errors. Each observation follows the tree's branches to a leaf; the leaf correction is added to the current prediction. All training responses fit one shared ensemble, rather than one separate model per drug.

A tree can first split on a fingerprint bit and then on a gene-expression value. Another branch can use a different expression feature or threshold. Expression therefore need not have the same effect for every drug, unlike our additive Ridge model. Fingerprint bits represent molecular patterns; a single bit is not a guaranteed unique chemical group because hashed fingerprints can have collisions.

A schematic branch such as 'fingerprint bit present -> expression above threshold -> correction -0.2' illustrates the mechanism; it is not an extracted biological finding from our fitted model.

## Parameter choices

The search compares **two hyperparameters in four combinations**, not four independently tuned hyperparameters:

| Maximum depth | Minimum child weight |
|---:|---:|
| 3 | 1 |
| 3 | 5 |
| 5 | 1 |
| 5 | 5 |

Depths 3 and 5 compare modest levels of tree complexity. Greater depth permits more nested conditions. Minimum child weight constrains the sum of training-loss Hessians within a child; for our equally weighted squared-error objective, values 1 and 5 correspond to minimum training-row counts in that child. These are response rows, not unique cells, and are unrelated to the 50/30-cell scoring rule.

Other settings are learning rate 0.05, row subsampling 0.8, feature subsampling 0.5 per tree, L2 leaf-weight penalty 1, L1 penalty 0, CPU histogram trees with 128 bins, and 8 CPU threads. No additional expression transformation or fingerprint scaling is fitted.

The four combinations form a small, practical search. More candidates can improve the selected validation score but do not guarantee better unseen-cell or cross-screen performance. A larger search can also select a setting that happens to suit this particular validation split. The present goal is a reproducible nonlinear reference within a manageable tuning budget.

## Why extend the training limit?

The initial experiment allowed 1,000 rounds. All four fits reached that limit, and the selected model's best iteration was round 997. We therefore repeat the same four-candidate search with a **3,000-round ceiling**, retaining learning rate 0.05 and early-stopping patience 50. This change responds to the unfinished validation learning curves.

One round adds one regression tree. Training stops when it reaches the ceiling or completes 50 consecutive rounds without a new minimum validation RMSE. The best validation iteration is used for prediction, including when later rounds were fitted while waiting for early stopping. More trees are useful only while they improve generalization; a larger ceiling lets validation make that choice within a broader budget.

Selection uses overall response-row RMSE on all 6,183 GDSC2 validation responses. Final reporting uses equally weighted per-drug metrics, as for the other models. The training-only fit is retained without a training-plus-validation refit. Test and CTRPv2 scores do not select settings.

The original 1,000-round results and original training script are retained in [the initial experiment folder](../reports/xgboost/initial_1000/README.md).

## Three training seeds and uncertainty

The four-candidate search uses seed **718**. After selecting depth and minimum child weight, the same configuration and early-stopping rule are evaluated with seeds **608, 718, and 828**. The selected seed-718 fit is reused. Each seed can select a different best iteration from its own validation curve; model architecture, training splits, preprocessing, learning rate, and stopping rule remain fixed.

Random row and feature sampling make the training seed relevant. We calculate metrics separately for each seed and report their mean and sample standard deviation (ddof=1). Predictions are not averaged into an ensemble, and no seed is selected for having the best test score.

Two uncertainty summaries answer different questions:

- **Across-seed standard deviation:** sensitivity to training randomness on the fixed data split.
- **Drug-bootstrap 95% confidence interval:** variation in the macro result across eligible drugs for one fixed trained model, using 5,000 resamples and bootstrap seed 718.

The bootstrap seed is a separate statistical resampling setting, not an additional model-training seed. Three seeds also do not measure uncertainty from choosing a different train/test split.

## Reading the findings

Lower RMSE than Ridge supports this nonlinear predictor under the tested setup. It does not isolate which input source produced the improvement. The full MLP, retrained drug-only MLP, and shuffled-expression control will address expression contribution.

External evaluation tests whether any gains persist in the independent CTRPv2 response screen. Held-out shared and naturally new cell groups have different mixtures of cells and drugs; the completed [matched-pair analysis](../reports/matched_transfer/README.md) makes direct cross-screen comparisons on identical combinations.

See the [result](../reports/xgboost/README.md) for actual fitted rounds, selected settings, per-seed results, and baseline comparisons. Implementation is in [train_xgboost.py](../scripts/train_xgboost.py).

