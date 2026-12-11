# Cross Screen Generalization of Cancer Drug Response Models

This project uses gene expression and drug structure to predict how sensitive a cancer cell line is to a drug. After preprocessing, we use selected GDSC2 cell-drug responses for model development and selected responses from the independent CTRPv2 screen for external evaluation.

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

After preprocessing, we use **629 cell lines, 246 drugs, and 51,446 measured cell-drug pairs from GDSC2**. These counts describe the selected study cohort. The team's existing **shared_data_v1** package, stored locally in `data/shared_data_v1/`, supplies the processed responses, fixed splits, and features. This rebuild reads and summarizes that package.

The earlier preparation retained finite log IC50 targets with matched cell identities, valid drug structures, and common expression coverage, then removed unresolved duplicate cell-drug pairs. The selected GDSC2 cohort was split by cell line, and the selected CTRPv2 responses were restricted to drugs represented in GDSC2 training. Source and preprocessing records are saved in the package's `manifest.json` and `audit_provenance/`; see the [data overview](docs/data.md) for details.

The [preprocessing guide](preprocessing/README.md) links the original audit and build code. Run `python preprocessing/shared_preprocessing.py verify` to check the frozen split, package hashes, and training-only expression fit.

### Splits and evaluation groups

GDSC2 training, validation, and test sets contain different cell identities. Training fits model parameters, validation selects settings, and the test set evaluates held-out cells. CTRPv2 labels are reserved for external evaluation.

| CTRPv2 group | Definition and role |
|---|---|
| Held-out shared cells | GDSC2 test cells measured in CTRPv2; main evaluation of cross-screen transfer |
| Naturally new cells | Cells absent from the available GDSC2 source table; main evaluation on another screen and new cell identities |

Both groups contain cell lines whose responses were not used for model training. The difference is whether those cells are represented in the available GDSC2 data.

- **Held-out shared cells** appear in both the GDSC2 test set and CTRPv2. They were deliberately held out during training, allowing us to evaluate predictions for the same cell identities across two response screens.
- **Naturally new cells** appear in CTRPv2 but are absent from the available GDSC2 source table. They test transfer to another screen and to cell identities outside the GDSC2 source cohort.

BUT: *Shared cells do not necessarily have the same drugs measured in both screens. The matched-pair analysis further restricts the comparison to identical cell-drug combinations.*

## Data exploration results

The table summarizes the selected data used for model development and primary evaluation. Counts and target summaries come from [data_summary.csv](reports/data_summary.csv).

| Dataset or group | Cell lines | Drugs | Response pairs | Median log IC50 |
|---|---:|---:|---:|---:|
| GDSC2 training | 427 | 246 | 35,095 | 1.190 |
| GDSC2 validation | 76 | 242 | 6,183 | 1.211 |
| GDSC2 test | 126 | 244 | 10,168 | 1.184 |
| CTRPv2 held-out shared cells | 116 | 87 | 5,759 | 1.745 |
| CTRPv2 naturally new cells | 256 | 87 | 12,153 | 1.709 |

Each row is one measured cell-drug combination; not every cell was tested against every drug. The three GDSC2 splits have **no overlapping cells**. All five tables shown above have **no missing or nonfinite targets and no duplicate pairs within a table**.

These counts cover the selected response tables before per-drug reporting filters. Later per-drug reporting requires at least 50 training cells and 30 evaluation cells per drug, so scored panels will be smaller.

### Model inputs

| Feature file | Contents |
|---|---|
| `expression_features.npz` | 886 cells by 5,000 genes |
| `drug_fingerprints.npz` | 246 drugs by 2,048 Morgan fingerprint bits |
| `drug_graphs.npz` | Molecular graphs with 53 features per atom and 14 per directed bond |

Each response row uses `cell_index` and `drug_index` to retrieve its expression vector and drug representation. The 886-row expression registry covers both screens and includes additional cells beyond the primary evaluation groups; only **427 cells** belong to training.

### Expression preprocessing

We use the supplied features, which were constructed as follows:

1. Apply `log2(TPM + 1)` once to the common-source RNA-seq matrix containing **42,209 genes**.
2. Using only the **427 unique GDSC2 training cells**, remove genes with zero expression variance and retain the **5,000 genes with the highest variance**.
3. Standardize each selected gene using its training-cell mean and population standard deviation. Apply the same selected genes and scaling parameters to validation, test, and external cells.

Each cell is therefore represented by 5,000 expression values. This feature count was fixed during team preprocessing; it has not been optimized in this rebuild.

### Training response distribution

![Distribution of GDSC2 training log IC50 values](reports/train_response_distribution.png)

The training median is **1.190**, and the middle 50% lies between **-0.748 and 2.395**. Negative log IC50 values are valid and correspond to IC50 below one micromolar. Finite fitted IC50 values outside the tested dose range are retained and flagged.

Higher pooled CTRPv2 medians reflect different cell and drug mixtures as well as screen differences. The [matched-pair analysis](#matched-pair-transfer-results) below compares identical combinations across screens.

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

We compare the models using per-drug RMSE and Spearman correlation, with confidence intervals and paired comparisons.

## Drug-mean baseline results

For each drug, we calculate the mean of its **GDSC2 training log IC50 values** and use that value to predict every evaluation cell. This baseline uses neither expression nor molecular features.

| Evaluation group | Drugs | Response pairs | Macro RMSE | 95% CI |
|---|---:|---:|---:|---|
| GDSC2 test | 134 | 8,688 | 1.202 | 1.122 to 1.283 |
| CTRPv2 held-out shared cells | 65 | 4,985 | 1.818 | 1.640 to 2.022 |
| CTRPv2 naturally new cells | 71 | 10,889 | 1.875 | 1.686 to 2.085 |

Results come from [drug_mean_summary.csv](reports/drug_mean_summary.csv). Training means and individual predictions are provided with a [short file guide](reports/drug_mean/README.md). **Macro RMSE** is the equally weighted mean of per-drug RMSE values; lower is better. The confidence intervals use 5,000 bootstrap resamples of the eligible drugs with seed 718 and describe uncertainty across drugs for this fixed baseline.

This establishes the reference for improvement beyond average drug response. External errors are higher, although the three reporting panels contain different drugs and cells; the [matched-pair analysis](#matched-pair-transfer-results) provides direct screen comparisons.

### Training data and scoring panels

All four models use the full preprocessed GDSC2 training set: **35,095 responses across 246 drugs**. The **134 drugs** in the internal-test results are the scoring panel, not the training set.

A drug enters a primary scoring panel only if it has **at least 50 training cells and 30 cells in that evaluation group**. The training threshold ensures some data support for learning that drug's response. The evaluation threshold reduces unstable per-drug estimates from very small samples, especially because macro averaging gives every drug equal weight. For example, a drug with 80 training cells and 20 test cells remains in training but is omitted from the internal-test summary.

## Ridge regression results

### Model structure

```mermaid
flowchart TD
    A["Cell features: gene expression<br/>5,000 continuous values"] --> C["Concatenation<br/>7,048-dimensional vector"]
    B["Drug features: Morgan fingerprint<br/>2,048 binary bits"] --> C
    C --> D["Ridge regression<br/>7,048 coefficients + 1 intercept"]
    D --> E["Predicted log IC50<br/>One continuous value; lower means more sensitive"]
```

For cell c and drug d, the prediction is:

```math
\hat{y}_{c,d} = b + \underbrace{\sum_{i=1}^{5000} w_i x_{c,i}}_{\text{Cell contribution}} + \underbrace{\sum_{j=1}^{2048} v_j f_{d,j}}_{\text{Drug contribution}}
```

| Symbol | Meaning |
|---|---|
| $c$ | Cell line |
| $d$ | Drug |
| $b$ | Fitted intercept |
| $x_{c,i}$ | Standardized expression value of gene $i$ in cell $c$ |
| $w_i$ | Regression coefficient for gene $i$ |
| $f_{d,j}$ | Morgan fingerprint bit $j$ for drug $d$, either 0 or 1 |
| $v_j$ | Regression coefficient for fingerprint bit $j$ |
| $\hat y_{c,d}$ | Predicted ln(IC50 / 1 micromolar) for the cell-drug pair |

The model learns one set of expression coefficients shared by all drugs and one set of fingerprint coefficients shared by all cells. Its cell and drug contributions are added together, with no expression-by-drug interaction terms.

### Fitting and results

Ridge fits a linear prediction from the 5,000 expression features and 2,048 fingerprint bits, with an L2 penalty to constrain coefficient size. We tested **alpha = 1, 10, 100, 1,000, and 10,000** using training data only. **Alpha = 1** had the lowest overall validation RMSE (**1.127**) among these candidates. The selected training-only model was then evaluated without a train-plus-validation refit.

| Evaluation group | Drug-mean RMSE | Ridge RMSE (95% CI) | Ridge Spearman |
|---|---:|---|---:|
| GDSC2 test | 1.202 | 1.132 (1.060 to 1.207) | 0.373 |
| CTRPv2 held-out shared cells | 1.818 | 1.668 (1.497 to 1.862) | 0.385 |
| CTRPv2 naturally new cells | 1.875 | 1.766 (1.580 to 1.975) | 0.343 |

Metrics use the same drug panels and macro averaging as the baseline. Ridge has lower average RMSE in all three groups. The paired drug-level bootstrap intervals for the RMSE changes are below zero in each group; values are recorded in [summary.csv](reports/ridge/summary.csv).

This provides a linear benchmark using expression and drug structure. The [MLP expression controls](#expression-contribution-drug-only-and-shuffled-expression-controls) assess the contribution of expression beyond structure. Full tuning records, predictions, and method details are described in the [Ridge file guide](reports/ridge/README.md). The [Ridge explanation](docs/ridge.md) covers shared expression coefficients, parameter selection, and metric interpretation with examples tied to the code.

***The main limitation of our Ridge model is that it assumes the same gene-expression effects for every drug, preventing it from capturing drug-specific relationships between expression and response.***

## XGBoost results

### Why include XGBoost?

XGBoost is the nonlinear tree-ensemble reference between the linear Ridge baseline and the neural models. It uses the same inputs as Ridge and the fingerprint MLP, so it provides a competitive comparison without requiring a learned molecular graph representation.

- **Against Ridge:** assess whether this nonlinear predictor improves on the additive linear model.
- **Against the fingerprint MLP:** assess whether the neural model improves on a conventional nonlinear method using the same features.
- **Alongside the MLP-GNN comparison:** help distinguish gains from nonlinear modeling from gains associated with molecular graph representations.
- **Across screens:** examine whether improvements within GDSC2 also persist in the independent CTRPv2 screen.

A complex neural model does not need to win for this comparison to be useful. Comparable or better XGBoost results would show that fixed fingerprints and tree ensembles remain effective for this study cohort. Expression-specific benefit is assessed with the [MLP expression controls](#expression-contribution-drug-only-and-shuffled-expression-controls).

### Model structure

```mermaid
flowchart TD
    A["Cell features: gene expression<br/>5,000 continuous values"] --> C["Concatenation<br/>7,048-dimensional vector"]
    B["Drug features: Morgan fingerprint<br/>2,048 binary bits"] --> C
    C --> T1["Regression tree 1<br/>Leaf correction h1"]
    C --> T2["Regression tree 2<br/>Leaf correction h2"]
    C --> TT["... Regression tree T<br/>Leaf correction hT"]
    T1 --> S["Initial prediction + 0.05 x sum of corrections"]
    T2 --> S
    TT --> S
    S --> Y["Predicted log IC50<br/>One continuous value; lower means more sensitive"]
```

```math
\hat y_{c,d}=b+\eta\sum_{t=1}^{T}h_t([x_c,f_d]).
```

Here $b$ is the initial constant prediction, $\eta=0.05$ is the learning rate, and $h_t$ is the correction from tree $t$ before learning-rate shrinkage. $T$ is selected using validation performance. During training, trees are added sequentially to correct the current errors. During prediction, each tree receives the same input vector, routes the pair through feature thresholds, and returns a numeric leaf value. All drugs and cells share one fitted ensemble.

Unlike our Ridge model, a tree can branch on a drug fingerprint bit and then on an expression feature. The relationship between expression and predicted response can therefore depend on drug structure. The [XGBoost model explanation](docs/xgboost.md) develops this mechanism, parameter choices, and metric interpretation.

### Training and results

The updated experiment compares maximum depths **3 and 5** with minimum child weights **1 and 5**: two hyperparameters and four combinations. The search uses seed **718**, learning rate **0.05**, at most **3,000 rounds**, and early stopping after **50 rounds** without improved validation RMSE. *The initial 1,000-round experiment reached its ceiling in every candidate, motivating this extension.*

The lowest overall GDSC2 validation RMSE selects the parameter combination. That combination is then evaluated using training seeds **608, 718, and 828**, keeping the data split, preprocessing, and training procedure fixed. Each seed uses its own validation curve to choose its best iteration. Final results report the **mean and sample standard deviation of metrics**, rather than averaging predictions.

The selected training-only models are evaluated on the same eligible drug panels as the baselines. The [result](reports/xgboost/README.md) explains the tuning records, per-seed predictions, paired comparisons, and uncertainty summaries. The [initial experiment](reports/xgboost/initial_1000/README.md) preserves the earlier code and results.

The selected settings are **maximum depth 5 and minimum child weight 5**. The seed-718 fit selected **1,327 trees**, with validation RMSE **1.068784**, and stopped after **1,377 fitted rounds**. Extending the limit improved its validation RMSE from **1.074644** in the initial experiment. Three candidates stopped early; one shallow-tree candidate reached the 3,000-round ceiling.

| Evaluation group | Drug-mean RMSE | Ridge RMSE | XGBoost RMSE (mean +/- SD) | XGBoost Spearman (mean +/- SD) |
|---|---:|---:|---:|---:|
| GDSC2 test | 1.2017 | 1.1323 | 1.0557 +/- 0.0052 | 0.4246 +/- 0.0061 |
| CTRPv2 held-out shared cells | 1.8182 | 1.6682 | 1.6066 +/- 0.0055 | 0.3990 +/- 0.0076 |
| CTRPv2 naturally new cells | 1.8752 | 1.7665 | 1.6737 +/- 0.0013 | 0.3960 +/- 0.0046 |

Results report the mean and sample standard deviation across training seeds **608, 718, and 828**. Standard deviation describes run-to-run variation. Per-seed drug-bootstrap 95% confidence intervals are provided in [summary_by_seed.csv](reports/xgboost/summary_by_seed.csv).

XGBoost has lower mean macro RMSE than drug-mean and Ridge in all three evaluation groups. Paired drug-bootstrap intervals for **18 of 18** seed/group/reference comparisons lie below zero; negative RMSE changes favor XGBoost. Full values are in [comparisons_by_seed.csv](reports/xgboost/comparisons_by_seed.csv).

![XGBoost validation curves for the four-candidate search and three training seeds](reports/xgboost/validation_curves.png)

The left panel shows all four search candidates and the original 1,000-round limit. The right panel shows the selected configuration from round 500 onward; dots mark the best validation round of each fit.

## Fingerprint MLP results

Model 2 is a multilayer perceptron (MLP). It uses the same expression and Morgan fingerprint inputs as Ridge and XGBoost, but learns separate neural encoders and a nonlinear prediction head. This comparison asks whether neural feature learning improves on the tree ensemble before introducing molecular graphs.

### Model structure

```mermaid
flowchart TD
    X["Gene expression<br/>5,000 values"] --> E["Expression encoder<br/>5,000 -> 256 -> 128"]
    F["Morgan fingerprint<br/>2,048 bits"] --> D["Drug encoder<br/>2,048 -> 256 -> 128"]
    E --> C["Concatenation<br/>128 + 128 = 256"]
    D --> C
    C --> H["Prediction head<br/>256 -> 128 -> 1"]
    H --> Y["Predicted log IC50<br/>Lower means greater sensitivity"]
```

```math
e_c=E_\theta(x_c),\qquad g_d=D_\phi(f_d),\qquad \hat y_{c,d}=H_\psi([e_c,g_d]).
```

The encoders learn 128-value representations for the cell and drug. ReLU activations introduce nonlinear relationships, and dropout regularizes hidden activations during training. The final linear layer returns one unrestricted continuous prediction. The model has **1,903,617 trainable parameters**. Each embedding is a learned combination of inputs, not a selection of 128 genes or fingerprint bits. Both encoders and the prediction head are trained jointly by backpropagation to minimize response-prediction MSE.

All drugs share the expression-encoder weights, while the nonlinear prediction head combines the cell representation with each drug representation. Expression effects on the final prediction can therefore depend on the drug. See [the MLP explanation](docs/mlp.md) for the layers, learning process, and parameter choices.

### Training and results

All **35,095 GDSC2 training responses** fit the network, and all **6,183 validation responses** control configuration and checkpoint selection. The supplied expression preprocessing is reused unchanged.

The four-candidate search crosses learning rates **0.001 and 0.0003** with dropout probabilities **0.1 and 0.3**, using selection seed **718**. AdamW uses weight decay **0.0001**, batch size **256**, at most **200 epochs**, and early stopping after **20 epochs** without a new minimum overall validation RMSE. Best validation weights are restored, and the training-only model is retained without refitting on training plus validation. Test and external labels are used only after settings and checkpoints are fixed.

Learning rate controls the size of weight updates. Dropout temporarily masks hidden activations during training and is disabled during evaluation. The four combinations compare two update sizes and two regularization levels. Encoder widths, batch size, optimizer, and weight decay are fixed design choices rather than searched settings.

The lowest overall validation RMSE at seed **718** selects the configuration. That fitted model is reused, and the same configuration is trained with seeds **608 and 828**. Each seed selects its own best validation checkpoint; test scores do not select a seed. All models use the same data splits and group-specific scoring panels. The [MLP result guide](reports/mlp/README.md) explains the tuning records, checkpoints, per-seed outputs, and paired comparisons.

The selected configuration is **learning rate 0.001, dropout 0.1**, with seed-718 validation RMSE **1.080914** at **epoch 33**. That fit completed **53 epochs** before early stopping, and its best weights were restored.

| Learning rate | Dropout | Best epoch | Validation RMSE | Selected |
|---:|---:|---:|---:|---|
| 0.001 | 0.1 | 33 | 1.080914 | Yes |
| 0.001 | 0.3 | 52 | 1.084766 | No |
| 0.0003 | 0.1 | 38 | 1.084918 | No |
| 0.0003 | 0.3 | 42 | 1.084680 | No |

An epoch is one full pass through the training responses. With batch size 256, weights are updated using groups of 256 response pairs. An MLP epoch differs from an XGBoost boosting round, which adds a tree.

| Seed | Best epoch | Fitted epochs |
|---:|---:|---:|
| 608 | 16 | 36 |
| 718 | 33 | 53 |
| 828 | 21 | 41 |

For example, seed 718 reached its best validation result at epoch 33, completed another 20 epochs without improvement, then restored the epoch-33 weights for prediction.

| Evaluation group | Ridge RMSE | XGBoost RMSE (mean +/- SD) | MLP RMSE (mean +/- SD) | MLP Spearman (mean +/- SD) |
|---|---:|---:|---:|---:|
| GDSC2 test | 1.1323 | 1.0557 +/- 0.0052 | 1.0694 +/- 0.0022 | 0.4164 +/- 0.0050 |
| CTRPv2 held-out shared cells | 1.6682 | 1.6066 +/- 0.0055 | 1.6297 +/- 0.0072 | 0.3766 +/- 0.0011 |
| CTRPv2 naturally new cells | 1.7665 | 1.6737 +/- 0.0013 | 1.7126 +/- 0.0081 | 0.3623 +/- 0.0083 |

The table reports mean and sample standard deviation (ddof=1) of separately evaluated metrics across **608, 718, and 828**. Predictions are not averaged into an ensemble. Seed SD describes training variation; the drug-bootstrap intervals describe variation across eligible drugs for a fixed model. Per-seed drug-bootstrap confidence intervals are in [summary_by_seed.csv](reports/mlp/summary_by_seed.csv).

XGBoost has lower mean macro RMSE than the fingerprint MLP in all three groups. MLP has lower mean macro RMSE than Ridge in all three groups. For this cohort and tuning budget, the neural fingerprint model does not improve macro RMSE over the tree ensemble. Paired drug-bootstrap RMSE-change intervals against Ridge lie below zero in **7 of 9** seed/group comparisons; the other two include zero. This distinguishes lower average error from evidence in every individual comparison. Paired per-seed RMSE differences against drug-mean, Ridge, and the matching-seed XGBoost model are provided in [comparisons_by_seed.csv](reports/mlp/comparisons_by_seed.csv). Negative changes favor the MLP.

![Fingerprint MLP validation curves for tuning and three-seed training](reports/mlp/validation_curves.png)

Thin gray dashed vertical lines mark the best validation epochs. All results use the same count-based drug panels as the earlier models. The retrained drug-only and shuffled-expression controls below assess expression contribution. The completed GNN comparison uses the same expression-encoder and prediction-head architectures while replacing the fingerprint drug encoder with a molecular graph encoder. Each model learns its own weights.

## Molecular GNN results

Model 3 replaces the MLP's fingerprint drug encoder with a molecular graph encoder. It uses the exact same expression-encoder and prediction-head classes, with independently learned weights. The comparison asks whether the chosen graph encoder improves response prediction over the fingerprint MLP.

### Model structure

```mermaid
flowchart TD
    X["Gene expression<br/>5,000 values"] --> E["Expression encoder<br/>5,000 -> 256 -> 128"]
    A["Molecular graph<br/>53 atom features; 14 bond features"] --> M["Atom projection and two message-passing layers<br/>64-dimensional atom states"]
    M --> R["Mean pooling over atoms<br/>64 -> 128 drug embedding"]
    E --> C["Concatenation<br/>128 + 128 = 256"]
    R --> C
    C --> H["Prediction head<br/>256 -> 128 -> 1"]
    H --> Y["Predicted log IC50"]
```

Atoms receive messages from bonded neighbors, using both the neighbor's state and the bond features. Two rounds let each atom incorporate information up to two bonds away. The final atom states are averaged within each molecule and mapped to a 128-value drug embedding. Molecular graphs remain disconnected from each other; cells and response labels are not graph nodes or edges.

The GNN has **1,384,577 trainable parameters**. Its expression encoder and prediction head match the MLP, while its drug encoder and total parameter count differ. The [GNN explanation](docs/gnn.md) describes the message equations, batching, assumptions, and relationship to the model comparison. This small bond-aware implementation follows the general [message-passing framework](https://proceedings.mlr.press/v70/gilmer17a.html).

### Training and results

The four-candidate search crossed learning rates **0.001 and 0.0003** with dropout probabilities **0.1 and 0.3**, using selection seed **718**. AdamW used weight decay **0.0001**, batch size **256**, at most **200 epochs**, and early stopping after **20 epochs** without improved overall validation RMSE. Graph depth and width were fixed. All **35,095 training responses** fit the models; all **6,183 validation responses** controlled selection. These choices match the MLP tuning budget.

The selected seed-718 fit was reused. Seeds **608 and 828** used the same selected settings and their own best validation checkpoints. There was no training-plus-validation refit. Test and external labels were read only after all settings and checkpoints were fixed.

The selected configuration is **learning rate 0.001, dropout 0.3**. Seed **718** reached validation RMSE **1.112667** at **epoch 143**, completed **163 epochs**, and restored its best weights before evaluation.

| Seed | Best epoch | Fitted epochs | Validation RMSE |
|---|---|---|---|
| 608 | 81 | 101 | 1.124716 |
| 718 | 143 | 163 | 1.112667 |
| 828 | 105 | 125 | 1.108935 |

| Evaluation group | Drugs | Response pairs | GNN macro RMSE (mean +/- SD) | GNN macro Spearman (mean +/- SD) |
|---|---|---|---|---|
| GDSC2 test | 134 | 8,688 | 1.1077 +/- 0.0085 | 0.3930 +/- 0.0018 |
| CTRPv2 held-out shared cells | 65 | 4,985 | 1.6740 +/- 0.0184 | 0.3784 +/- 0.0178 |
| CTRPv2 naturally new cells | 71 | 10,889 | 1.7798 +/- 0.0195 | 0.3485 +/- 0.0099 |

Results report means and sample standard deviations of metrics across **608, 718, and 828**, without averaging predictions. The [GNN result guide](reports/gnn/README.md) gives all four search candidates, per-seed drug-bootstrap intervals, paired comparisons, and file descriptions.

With this cohort and tuning budget, the fingerprint MLP has lower mean macro RMSE than the GNN in all three groups. Seven of nine paired seed/group drug-bootstrap intervals favor MLP; the other two include zero.

![Molecular GNN validation learning curves](reports/gnn/validation_curves.png)

Thin gray dashed vertical lines mark best validation epochs. Earlier smoke checks were separate from these formal results.

## Four-model results

The following macro RMSE values use the same drug panels within each evaluation group. Lower is better. Drug-mean is an additional reference.

| Evaluation group | Drug mean | Ridge | XGBoost | MLP | GNN |
|---|---|---|---|---|---|
| GDSC2 test | 1.2017 | 1.1323 | 1.0557 +/- 0.0052 | 1.0694 +/- 0.0022 | 1.1077 +/- 0.0085 |
| CTRPv2 held-out shared cells | 1.8182 | 1.6682 | 1.6066 +/- 0.0055 | 1.6297 +/- 0.0072 | 1.6740 +/- 0.0184 |
| CTRPv2 naturally new cells | 1.8752 | 1.7665 | 1.6737 +/- 0.0013 | 1.7126 +/- 0.0081 | 1.7798 +/- 0.0195 |

XGBoost, MLP, and GNN values are mean +/- sample SD across three seeds; drug-mean and Ridge are deterministic single fits. XGBoost has the lowest mean macro RMSE in all three groups. The GNN improves on Ridge internally, but has higher mean macro RMSE than Ridge in both external groups. RMSE ordering is descriptive and does not establish every pairwise difference. The [model comparison](reports/model_comparison/README.md) also reports Spearman, the observed ordering.

![Macro RMSE comparison across the completed models](reports/model_comparison/macro_rmse_comparison.png)

Error bars show seed SD for the three stochastic models. The complete values are in [model comparison summary.csv](reports/model_comparison/summary.csv). Expression controls, matched-pair transfer, and drug-class results follow below.

## Expression contribution: drug-only and shuffled-expression controls

These experiments answer whether the fingerprint MLP gains useful information from a cell's expression profile beyond drug structure and average drug response.

| Model or control | Inputs and purpose |
|---|---|
| Full MLP | Correctly matched expression plus fingerprints; the completed Model 2 |
| Drug-only MLP | Fingerprints only; removes the expression encoder and uses a 128 -> 128 -> 1 head to test prediction from drug structure alone |
| Shuffled-expression MLP | The exact full-MLP architecture, retrained after assigning expression profiles to different cells; tests whether correct cell-expression matching matters |

Drug-only learns from fingerprints with shared network weights. Drug-mean instead looks up each drug's training response mean. Both give the same prediction to every cell for a given drug, so their within-drug Spearman correlations are undefined.

Shuffling moves **whole expression vectors**, not individual genes or response rows. Profiles are permuted separately within training, validation, test, and naturally new cells, without self-matches. Each cell keeps one assigned profile throughout a run; held-out shared cells reuse their GDSC2 test-cell assignment in CTRPv2.

Each control independently uses the same four-candidate learning-rate/dropout search as the full MLP at seed **718**, then evaluates the selected settings with seeds **608, 718, and 828**. Training data, stopping rules, and drug reporting panels are unchanged.

| Evaluation group | Drug-mean RMSE | Drug-only RMSE | Shuffled-expression RMSE | Full MLP RMSE |
|---|---:|---:|---:|---:|
| GDSC2 test | 1.2017 | 1.2031 +/- 0.0014 | 1.2317 +/- 0.0056 | 1.0694 +/- 0.0022 |
| CTRPv2 held-out shared cells | 1.8182 | 1.8108 +/- 0.0008 | 1.7948 +/- 0.0166 | 1.6297 +/- 0.0072 |
| CTRPv2 naturally new cells | 1.8752 | 1.8700 +/- 0.0020 | 1.8758 +/- 0.0434 | 1.7126 +/- 0.0081 |

Neural-model values are mean +/- sample SD of separately evaluated metrics, without prediction averaging. For shuffled expression, variation across seeds includes both training randomness and a different expression permutation.

The full MLP has lower macro RMSE than both controls in every seed/group comparison. All **18 paired drug-bootstrap 95% intervals** for control-minus-full-MLP RMSE lie above zero (two controls x three seeds x three groups). Correctly matched expression therefore adds predictive information beyond the drug-only network for this fingerprint MLP, including both external groups.

![Expression-control macro RMSE comparison](reports/expression_controls/macro_rmse_comparison.png)

Blue bars show macro RMSE; gray error bars show seed SD for neural models. The [expression-control result guide](reports/expression_controls/README.md) includes selected settings, Spearman results, paired intervals, validation curves, and file descriptions.

## Matched-pair transfer results

This analysis compares the **same cell-drug combinations** in GDSC2 and CTRPv2, using the completed models. Their inputs are identical across screens, so each pair receives one common prediction evaluated against two observed responses.

Pairs come only from **GDSC2 test** and **CTRPv2 held-out shared cells**, matched by cell and drug identity. GDSC2 training and validation cells are excluded. The CTRPv2 responses are reserved for external evaluation and do not select model settings or checkpoints. Drugs are represented in training; the held-out unit is the **cell line**.

The exact overlap contains **2,850 pairs, 116 cells, and 83 drugs**. Requiring at least **50 training cells and 30 matched evaluation cells per drug** gives a common scoring panel of **2,298 pairs across 41 drugs**. This panel is smaller than either complete test group.

| Model | Matched GDSC2 macro RMSE | Matched CTRPv2 macro RMSE | RMSE change: CTRPv2 - GDSC2 |
|---|---:|---:|---:|
| Drug mean | 1.3086 | 1.7122 | 0.4036 |
| Ridge | 1.2126 | 1.5863 | 0.3737 |
| XGBoost | 1.1135 +/- 0.0110 | 1.5137 +/- 0.0069 | 0.4002 +/- 0.0042 |
| MLP | 1.1400 +/- 0.0074 | 1.5681 +/- 0.0111 | 0.4282 +/- 0.0085 |
| GNN | 1.1797 +/- 0.0209 | 1.5863 +/- 0.0191 | 0.4066 +/- 0.0280 |

XGBoost, MLP, and GNN report metric mean +/- sample SD across **608, 718, 828**; deterministic references have one fit. **All 11 fixed-fit paired cell-line bootstrap 95% intervals for RMSE change lie above zero.** Intervals use 5,000 resamples with seed 718, drawing cells together across drugs, screens, and models.

Across the 41 eligible drugs, the macro mean observed response change is **+0.3159 log IC50** (95% CI **0.1786 to 0.4499**), and macro within-drug cross-screen response Spearman is **0.5198**. Thus, cross-screen error persists even on identical pairs; differences in cohort composition do not fully explain the external performance gap.

![Model performance on identical held-out pairs](reports/matched_transfer/model_comparison.png)

The [matched-pair result guide](reports/matched_transfer/README.md) includes response agreement, model ranking metrics, per-seed paired intervals, and file descriptions.

## Drug-class transfer results

Drugs were grouped by Sanger target pathway. Five classes with at least three eligible matched drugs were compared on identical cell-drug pairs.

For XGBoost, RMSE increases were largest for **PI3K/MTOR signaling (+0.5287)** and **Cell cycle (+0.5063)**, and smallest for **RTK signaling (+0.1451)**. Each class contains 3-5 drugs.

![Drug-class RMSE changes on matched pairs](reports/drug_class/matched_class_transfer.png)

Error bars show SD across seeds 608, 718, and 828 for XGBoost, MLP, and GNN; Ridge uses **one** fit.

## Additional analyses *(Delete Later)*

- **Expression contribution:** completed drug-only and shuffled-expression comparisons; results are reported above.
- **Stability across runs:** XGBoost, MLP, and GNN are complete for **608, 718, and 828**, with metric means and sample standard deviations.
- **Drug-class transfer:** completed pathway summaries and matched-pair class comparisons.
- **Matched-pair transfer:** completed response-shift, ranking, and model-error comparisons on identical pairs.

## Repository files

| File or folder | Purpose |
|---|---|
| [README.md](README.md) | Project questions, data summary, model plan, file guide, and progress |
| [.gitignore](.gitignore) | Excludes local data, Python caches, environments, and training weights from Git |
| [requirements.txt](requirements.txt) | Package versions used by data exploration, evaluation, Ridge, XGBoost, and the fingerprint MLP |
| [scripts/explore_data.py](scripts/explore_data.py) | Reads response tables and feature shapes, checks split overlap, and produces the data summary and histogram |
| [scripts/data_utils.py](scripts/data_utils.py) | Loads the five study response tables and feature arrays, assembles fingerprint inputs, and extracts individual drug graphs |
| [scripts/drug_mean_baseline.py](scripts/drug_mean_baseline.py) | Calculates training-only drug means and evaluates the three test groups with per-drug RMSE and bootstrap confidence intervals |
| [scripts/evaluation.py](scripts/evaluation.py) | Shared per-drug RMSE, Spearman, count-based reporting panels, and bootstrap summary metrics |
| [scripts/analyze_transfer.py](scripts/analyze_transfer.py) | Rebuilds pathway annotations, summarizes existing model results by class, and evaluates exact matched pairs with paired cell-line bootstrap intervals |
| [scripts/plot_transfer_results.py](scripts/plot_transfer_results.py) | Plots matched-screen model RMSE, observed response agreement, and class-specific transfer changes |
| [metadata/README.md](metadata/README.md) | Sources and matching rules for the cached GDSC2 names and Sanger pathway annotations |
| `metadata/GDSC2_drug_names.csv`, `sanger_compounds.csv`, `sources.json` | Raw name/target-pathway tables and original source URLs, retrieval date, byte counts, and SHA256 hashes |
| [reports/matched_transfer/README.md](reports/matched_transfer/README.md) | Matched-panel definitions, measured response shifts, model transfer results, bootstrap method, and all matched-output file meanings |
| `reports/matched_transfer/*.csv` | Exact matched pairs, common predictions, prediction consistency, response statistics, per-drug model metrics, and per-seed/aggregate summaries |
| `reports/matched_transfer/model_comparison.png`, `response_agreement.png` | Same-pair model RMSE and observed cross-screen response/ranking agreement |
| [reports/drug_class/README.md](reports/drug_class/README.md) | Pathway coverage, complete-group and matched-class results, interpretation, and all class-output file meanings |
| `reports/drug_class/*.csv` | Rebuilt drug annotations, class coverage, and per-seed/aggregate class metrics for native groups and exact matched panels |
| [reports/drug_class/matched_class_transfer.png](reports/drug_class/matched_class_transfer.png) | RMSE changes for five informative classes with at least three eligible matched drugs |
| [scripts/train_expression_controls.py](scripts/train_expression_controls.py) | Defines the drug-only MLP, builds fixed within-cohort expression permutations, and independently tunes and evaluates both controls with three seeds |
| [scripts/plot_expression_controls.py](scripts/plot_expression_controls.py) | Combines control/full-MLP results and paired comparisons, then plots macro RMSE and validation curves |
| [reports/expression_controls/README.md](reports/expression_controls/README.md) | Explains the control designs, actual results, selected settings, and all control files and columns |
| [reports/expression_controls/summary.csv](reports/expression_controls/summary.csv) | Drug-mean, full-MLP, and both controls' metric means and seed SD on the three common reporting panels |
| [reports/expression_controls/comparisons_by_seed.csv](reports/expression_controls/comparisons_by_seed.csv) | Control-minus-reference paired RMSE changes and drug-bootstrap intervals against drug-mean and matching-seed full MLP |
| [reports/expression_controls/macro_rmse_comparison.png](reports/expression_controls/macro_rmse_comparison.png) | Blue-bar expression-control RMSE comparison with gray seed-SD error bars |
| [reports/expression_controls/validation_curves.png](reports/expression_controls/validation_curves.png) | Each control's four-candidate search and three-seed validation curves with gray dashed best-epoch guides |
| `reports/expression_controls/drug_only/`, `shuffled_expression/` | Independent searches, selected configurations, per-seed predictions/metrics, and aggregate summaries; shuffled seed folders also record cell-to-donor expression mappings |
| `runs/expression_controls/<control>/` | Local search and best-validation model checkpoints and execution logs; excluded from Git |
| [scripts/train_ridge.py](scripts/train_ridge.py) | Fits five Ridge candidates on training data, selects alpha on validation, and evaluates the selected model |
| [scripts/gnn_model.py](scripts/gnn_model.py) | Defines bond-aware message passing, molecule pooling, and the GNN with the MLP expression encoder and prediction head |
| [scripts/train_gnn.py](scripts/train_gnn.py) | Runs the four-candidate validation search and three-seed evaluation for the molecular GNN |
| [docs/gnn.md](docs/gnn.md) | Explains graph features, message passing, batching, tuning, evaluation, and separate smoke checks |
| [scripts/plot_gnn_results.py](scripts/plot_gnn_results.py) | Plots GNN search and three-seed validation curves with gray dashed best-epoch guides |
| [scripts/compare_models.py](scripts/compare_models.py) | Combines completed model summaries on common panels and plots macro RMSE with seed SD |
| [reports/gnn/README.md](reports/gnn/README.md) | GNN protocol, selected configuration, measured results, and file/column guide |
| [reports/gnn/validation_search.csv](reports/gnn/validation_search.csv) | Four candidates' validation scores, best/fitted epochs, runtimes, and selection flag |
| [reports/gnn/validation_history.csv](reports/gnn/validation_history.csv) | Epoch-level training MSE and validation RMSE for the four search candidates |
| [reports/gnn/selected_config.json](reports/gnn/selected_config.json) | Selected hyperparameters, graph architecture, stopping settings, seeds, and environment |
| [reports/gnn/seed_details.csv](reports/gnn/seed_details.csv) | Best/fitted epochs, validation RMSE, and runtime for each final seed |
| [reports/gnn/summary_by_seed.csv](reports/gnn/summary_by_seed.csv) | Per-seed macro metrics and drug-bootstrap RMSE intervals |
| [reports/gnn/stability_summary.csv](reports/gnn/stability_summary.csv) | Means and sample standard deviations of metrics across three seeds |
| [reports/gnn/comparisons_by_seed.csv](reports/gnn/comparisons_by_seed.csv) | Paired RMSE changes and intervals against drug-mean, Ridge, XGBoost, and MLP |
| [reports/gnn/validation_curves.png](reports/gnn/validation_curves.png) | GNN parameter-search and three-seed learning curves |
| `reports/gnn/seed_608/`, `seed_718/`, `seed_828/` | Each seed's history, predictions, per-drug metrics, summary, and comparisons |
| `reports/gnn/predictions.csv`, `per_drug.csv`, `summary.csv`, `comparisons.csv` | Primary seed-718 outputs, identical to corresponding seed-folder files |
| `runs/gnn/seed_<seed>/model.pt` | Best-validation GNN weights and training metadata; excluded from Git |
| [reports/model_comparison/README.md](reports/model_comparison/README.md) | Common-panel RMSE/Spearman comparison and uncertainty explanation |
| [reports/model_comparison/summary.csv](reports/model_comparison/summary.csv) | All five methods' group-wise metric means, seed SDs, and panel counts |
| [reports/model_comparison/macro_rmse_comparison.png](reports/model_comparison/macro_rmse_comparison.png) | Macro RMSE comparison with seed SD error bars for stochastic models |
| [scripts/mlp_model.py](scripts/mlp_model.py) | Defines the expression encoder, fingerprint encoder, and nonlinear prediction head |
| [scripts/train_mlp.py](scripts/train_mlp.py) | Tunes four learning-rate/dropout combinations on validation and evaluates three training seeds |
| [scripts/plot_mlp_results.py](scripts/plot_mlp_results.py) | Plots MLP parameter-search and selected three-seed validation curves |
| [docs/mlp.md](docs/mlp.md) | MLP architecture, embedding meanings, optimization, tuning, and evaluation explanation |
| [reports/mlp/README.md](reports/mlp/README.md) | MLP training settings, measured results, and output-file guide |
| [reports/mlp/validation_search.csv](reports/mlp/validation_search.csv) | Four candidates' settings, best/fitted epochs, validation RMSE, runtime, and selection flag |
| [reports/mlp/validation_history.csv](reports/mlp/validation_history.csv) | Training MSE and validation RMSE at every epoch for all four search candidates |
| [reports/mlp/selected_config.json](reports/mlp/selected_config.json) | Selected learning rate and dropout, architecture, optimizer, and stopping settings |
| [reports/mlp/seed_details.csv](reports/mlp/seed_details.csv) | Best/fitted epochs, validation RMSE, and runtime for each training seed |
| [reports/mlp/summary_by_seed.csv](reports/mlp/summary_by_seed.csv) | Each seed's macro metrics and drug-bootstrap RMSE confidence intervals |
| [reports/mlp/stability_summary.csv](reports/mlp/stability_summary.csv) | Mean and sample standard deviation of metrics across the three seeds |
| [reports/mlp/comparisons_by_seed.csv](reports/mlp/comparisons_by_seed.csv) | Paired RMSE changes against drug-mean, Ridge, and the matching-seed XGBoost model |
| [reports/mlp/validation_curves.png](reports/mlp/validation_curves.png) | Validation learning curves for the parameter search and three selected-configuration fits |
| `reports/mlp/seed_608/`, `seed_718/`, `seed_828/` | Each seed's training history, predictions, per-drug metrics, macro summary, and comparisons |
| `reports/mlp/predictions.csv`, `per_drug.csv`, `summary.csv`, `comparisons.csv` | Primary seed-718 outputs, identical to the corresponding seed-folder files |
| `runs/mlp/seed_<seed>/model.pt` | Best-validation model weights and training metadata for each seed; excluded from Git |
| [scripts/train_xgboost.py](scripts/train_xgboost.py) | Runs the 3,000-round four-candidate validation search and evaluates the selected configuration with three training seeds |
| [scripts/plot_xgboost_results.py](scripts/plot_xgboost_results.py) | Plots the four-candidate and selected three-seed validation curves |
| [reports/xgboost/README.md](reports/xgboost/README.md) | XGBoost settings, selection procedure, and explanations of its result files |
| [reports/xgboost/validation_search.csv](reports/xgboost/validation_search.csv) | Candidate settings, best and fitted rounds, validation RMSE, runtime, and selection flag |
| [reports/xgboost/validation_history.csv](reports/xgboost/validation_history.csv) | Round-by-round validation RMSE for all four candidates |
| [reports/xgboost/validation_curves.png](reports/xgboost/validation_curves.png) | Validation learning curves for parameter selection and three-seed training |
| [reports/xgboost/predictions.csv](reports/xgboost/predictions.csv) | Primary seed-718 observed and predicted responses for all 28,080 primary evaluation pairs |
| [reports/xgboost/per_drug.csv](reports/xgboost/per_drug.csv) | Primary seed-718 per-drug RMSE, Spearman, cell counts, and reporting eligibility |
| [reports/xgboost/summary.csv](reports/xgboost/summary.csv) | Primary seed-718 macro metrics and drug-bootstrap RMSE confidence intervals |
| [reports/xgboost/comparisons.csv](reports/xgboost/comparisons.csv) | Paired RMSE changes against drug-mean and Ridge with bootstrap intervals |
| [reports/xgboost/selected_config.json](reports/xgboost/selected_config.json) | Selected tree settings, fixed training parameters, and the three training seeds |
| [reports/xgboost/seed_details.csv](reports/xgboost/seed_details.csv) | Best and fitted rounds, validation RMSE, and training time for each seed |
| [reports/xgboost/summary_by_seed.csv](reports/xgboost/summary_by_seed.csv) | Macro metrics and drug-bootstrap intervals for each seed and evaluation group |
| [reports/xgboost/stability_summary.csv](reports/xgboost/stability_summary.csv) | Mean and sample standard deviation of RMSE and Spearman across the three seeds |
| [reports/xgboost/comparisons_by_seed.csv](reports/xgboost/comparisons_by_seed.csv) | Paired RMSE changes against drug-mean and Ridge, separately for each seed |
| `reports/xgboost/seed_608/`, `seed_718/`, `seed_828/` | Each seed's validation history, predictions, per-drug metrics, summary, and paired comparisons |
| [reports/xgboost/initial_1000/README.md](reports/xgboost/initial_1000/README.md) | Preserved original 1,000-round experiment, including its original training script |
| `runs/xgboost/seed_<seed>/model.ubj` | Each seed's trained model and best-iteration metadata; excluded from Git |
| `runs/xgboost/model.ubj` | Selected seed-718 model, retained as the primary-model path; excluded from Git |
| [reports/ridge/README.md](reports/ridge/README.md) | Ridge fitting choices and explanations of its result files |
| [reports/ridge/validation_search.csv](reports/ridge/validation_search.csv) | Validation RMSE, solver iterations, runtime, and selection flag for the five alpha candidates |
| [reports/ridge/predictions.csv](reports/ridge/predictions.csv) | Ridge predictions and observed responses for all 28,080 primary evaluation pairs |
| [reports/ridge/per_drug.csv](reports/ridge/per_drug.csv) | Per-drug Ridge RMSE, Spearman correlation, and reporting eligibility |
| [reports/ridge/summary.csv](reports/ridge/summary.csv) | Macro Ridge results and paired RMSE changes relative to the drug-mean baseline |
| `runs/ridge/model.npz` | Fitted Ridge coefficients, intercept, and selected alpha; excluded from Git |
| [reports/drug_mean_summary.csv](reports/drug_mean_summary.csv) | Drug-mean macro RMSE, confidence intervals, and scored panel sizes |
| [reports/drug_mean_per_drug.csv](reports/drug_mean_per_drug.csv) | Per-drug RMSE, cell counts, and reporting eligibility for each evaluation group |
| [reports/drug_mean/README.md](reports/drug_mean/README.md) | Short explanation of the training-means and individual-prediction CSV files |
| [reports/drug_mean/training_means.csv](reports/drug_mean/training_means.csv) | Training-only mean log IC50 and training cell count for each of the 246 drugs |
| [reports/drug_mean/predictions.csv](reports/drug_mean/predictions.csv) | Observed and predicted responses for all 28,080 primary evaluation pairs, before reporting filters |
| [docs/data.md](docs/data.md) | Detailed data source, group definitions, column meanings, and feature layout |
| [docs/xgboost.md](docs/xgboost.md) | XGBoost model role, tree prediction, search rationale, and three-seed interpretation |
| [docs/ridge.md](docs/ridge.md) | Ridge concepts, shared expression coefficients, validation choices, metrics, and their implementation |
| [reports/data_summary.csv](reports/data_summary.csv) | Dataset sizes, target quartiles, missing-value counts, and duplicate-pair counts |
| [reports/train_response_distribution.png](reports/train_response_distribution.png) | Histogram of the GDSC2 training log IC50 target |
| `data/shared_data_v1/` | Local shared response tables, feature matrices, registries, and preprocessing metadata; excluded from Git |

`data_utils.py` provides shared data-loading functions for the models. It uses each response row's `cell_index` and `drug_index` to retrieve the corresponding expression and drug features. For Ridge and XGBoost, it combines 5,000 expression values and 2,048 fingerprint bits into a 7,048-feature input vector and returns the response as the target. It also extracts individual molecular graphs for the GNN. It reads the team's preprocessed features without fitting additional preprocessing.

## Project steps

- [x] Define the prediction task and research questions.
- [x] Explore the datasets and document their columns.
- [x] Add shared data-loading functions for model inputs.
- [x] Evaluate the drug-mean baseline.
- [x] Fit and evaluate ridge regression.
- [x] Fit and evaluate XGBoost with three training seeds.
- [x] Build and evaluate the fingerprint MLP with three training seeds.
- [x] Implement the molecular GNN and check graph batching and gradients.
- [x] Train and evaluate the GNN with three seeds, then compare all four models.
- [x] Retrain and evaluate drug-only and shuffled-expression MLP controls with three seeds.
- [x] Complete drug-class analysis and matched-pair transfer analysis.
- [ ] Investigate a focused model improvement.
- [ ] Write the final report.
