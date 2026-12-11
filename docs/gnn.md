# Understanding the molecular GNN

Model 3 replaces the fingerprint drug encoder with a molecular graph encoder. It imports the exact same `ExpressionEncoder` and `PredictionHead` classes used by the MLP, while learning its own weights. This follows the revised proposal's comparison with matched expression-encoder and prediction-head architectures.

**Status:** the four-candidate validation search and formal evaluation with seeds 608, 718, and 828 are complete. Smoke checks are documented separately. See [the result guide](../reports/gnn/README.md) for measured performance.

## Inputs and model structure

A response row is still one cell-drug pair. Its cell index retrieves the same 5,000 expression features. Its drug index now identifies a molecular graph rather than a 2,048-bit fingerprint.

```mermaid
flowchart TD
    X["Gene expression<br/>5,000 values"] --> E["Expression encoder<br/>5,000 -> 256 -> 128"]
    A["Drug graph<br/>53 atom features; 14 bond features"] --> P["Atom projection<br/>53 -> 64"]
    P --> M["Two bond-aware message-passing layers<br/>64-dimensional atom states"]
    M --> R["Mean over atoms<br/>Linear 64 -> 128; ReLU"]
    E --> C["Concatenate<br/>128 + 128 = 256"]
    R --> C
    C --> H["Prediction head<br/>256 -> 128 -> 1"]
    H --> Y["Predicted log IC50"]
```

The model has **1,384,577 trainable parameters**. The GNN and MLP have the same cell encoder, prediction head, and drug output dimension, but different drug encoders and parameter counts. This compares the chosen graph and fingerprint models; it does not isolate input format independently of encoder design.

## What the graph contains

The supplied preprocessing package contains 246 graphs, with 7,594 atoms and 16,594 directed edges in total. These are the same registered drugs used by earlier models.

- **Atoms are nodes.** Their 53 features encode element, degree, charge, hydrogen count, hybridization, chirality, aromaticity, ring membership, and scaled atomic mass.
- **Bonds are edges.** Their 14 features encode bond type, stereo, conjugation, and ring membership.
- Each chemical bond appears in both directions. No self-loops are added; each update explicitly includes the atom's own state.
- All supplied molecular fragments are retained, and pooling includes every atom.

These are molecular graphs, not networks of cells, genes, or response measurements. Connectivity and atom/bond features are independent of response labels.

## Message passing

An initial linear layer and ReLU map each atom's 53 features to a 64-dimensional state. For a directed bond from atom u to atom v, each layer computes a message using the source atom state and the bond vector:

```math
m_{u\to v}^{(\ell)}=\mathrm{ReLU}\!\left(W_m^{(\ell)}[h_u^{(\ell-1)},b_{uv}]+a_m^{(\ell)}\right).
```

The receiving atom averages its incoming messages and combines this average with its own state:

```math
\bar m_v^{(\ell)}=\frac{\sum_{u\in\mathcal N(v)}m_{u\to v}^{(\ell)}}{\max(1,|\mathcal N(v)|)},\qquad h_v^{(\ell)}=\mathrm{Dropout}\!\left(\mathrm{ReLU}\!\left(W_{\mathrm{upd}}^{(\ell)}[h_v^{(\ell-1)},\bar m_v^{(\ell)}]+a_{\mathrm{upd}}^{(\ell)}\right)\right).
```

An isolated atom receives a zero neighbor message and keeps a learnable self-state update. The two layers have separate weights, shared across atoms and drugs within each layer. After two layers, an atom can incorporate information up to two bonds away.

Mean pooling averages final atom states within each molecule. A linear 64-to-128 layer and ReLU produce its drug embedding. The prediction head then combines cell and drug representations:

```math
g_d=\mathrm{ReLU}\!\left(W_r\frac{1}{|V_d|}\sum_{v\in V_d}h_v^{(2)}+a_r\right),\qquad \hat y_{c,d}=H_\psi([E_\theta(x_c),g_d]).
```

All components learn jointly from response-prediction MSE. The final output is unrestricted, allowing valid negative log IC50 predictions.

This small bond-aware implementation follows the general [MPNN framework of Gilmer et al. (2017)](https://proceedings.mlr.press/v70/gilmer17a.html). It is not a reproduction of a named drug-response architecture.

## Implementation and batching

[gnn_model.py](../scripts/gnn_model.py) defines tensor preparation, message passing, pooling, and the complete model, using the existing PyTorch dependency.

All registered molecules form one disconnected graph batch using the package's global atom indices. `atom_batch` assigns each atom to its molecule. There are no edges between molecules; neighbor aggregation and pooling cannot exchange information across drugs.

During each training minibatch, drug embeddings are recomputed with current weights and dropout. Response rows select embeddings by drug index. Repeated occurrences of a drug in that minibatch share its graph embedding and graph-dropout realization. Gradients accumulate through the shared encoder; no embeddings are cached across training updates.

During evaluation, weights are fixed and dropout is disabled. Drug embeddings are computed once per evaluation call, then the expression encoder and prediction head process response-row batches.

## Training and selection

[train_gnn.py](../scripts/train_gnn.py) follows the existing MLP procedure.

| Setting | Value |
|---|---|
| Training / validation responses | 35,095 / 6,183 GDSC2 responses |
| Graph encoder | Two message layers; width 64; mean pooling; embedding width 128 |
| Learning rates searched | 0.001 and 0.0003 |
| Dropout probabilities searched | 0.1 and 0.3 |
| Search size and seed | Four combinations at seed 718 |
| Optimizer / loss | AdamW; weight decay 0.0001; MSE |
| Batch size | 256 response pairs |
| Epoch limit / patience | 200 / 20 |
| Selection metric | Lowest overall validation RMSE |
| Final training seeds | 608, 718, 828 |
| Execution | Designated compmed_project environment; CPU; eight threads |

Graph width and depth are fixed design choices, not extra searched settings. The search size and stopping rules match the MLP budget; runtimes and parameter counts need not match.

The selected seed-718 fit is reused. Seeds 608 and 828 use the selected settings and their own best validation checkpoints. There is no training-plus-validation refit. Test and external labels are read only after settings and checkpoints are fixed.

To reproduce the formal training, run this from the project root:

```powershell
& "D:\download\anaconda\envs\compmed_project\python.exe" -B -X utf8 scripts/train_gnn.py
```

## Evaluation

All 246 drugs remain in training. The shared 50-training-cell / 30-evaluation-cell reporting rule gives panels of 134 drugs internally, 65 in CTRPv2 held-out shared cells, and 71 in naturally new cells.

Each seed is scored separately. Results report metric means and sample standard deviations, without averaging predictions. Per-seed RMSE intervals use 5,000 drug-bootstrap resamples with bootstrap seed 718.

Paired RMSE differences compare GNN with drug-mean, Ridge, and corresponding-seed XGBoost and MLP models. Negative changes favor GNN. The [MLP expression controls](../reports/expression_controls/README.md) are complete. The [matched-pair analysis](../reports/matched_transfer/README.md) and [drug-class analysis](../reports/drug_class/README.md) are also complete. Paired model-versus-model tests with multiple-testing correction remain a later step.

## Checks completed before formal training

In-memory checks confirmed disconnected batching, agreement between separate and batched molecule encoding, atom-order invariance, use of bond features, finite gradients through every parameter, and one output per response pair. Smoke checks used a few training updates only. No smoke predictions, weights, or performance reports were saved.

## Interpretation and limitations

The main representation comparison is GNN versus fingerprint MLP. XGBoost remains the conventional nonlinear reference. Only 246 unique drugs supply distinct structures, despite the larger response table. Two message layers and mean pooling are limited choices, and the current split does not test unseen-drug generalization. The [formal results](../reports/gnn/README.md) report where this graph encoder improves or loses performance under the fixed comparison.

## Selected configuration and measured comparison

The selected configuration is **learning rate 0.001, dropout 0.3**. Seed **718** reached validation RMSE **1.112667** at **epoch 143**, completed **163 epochs**, and restored its best weights before evaluation.

With this cohort and tuning budget, the fingerprint MLP has lower mean macro RMSE than the GNN in all three groups. Seven of nine paired seed/group drug-bootstrap intervals favor MLP; the other two include zero.

See [the common-panel model comparison](../reports/model_comparison/README.md) for all completed methods.

## Model capacity

| Component | Fingerprint MLP parameters | Molecular GNN parameters |
|---|---:|---:|
| Expression encoder | 1,313,152 | 1,313,152 |
| Drug encoder | 557,440 | 38,400 |
| Prediction head | 33,025 | 33,025 |
| Total | 1,903,617 | 1,384,577 |

The expression encoder and prediction head match exactly in architecture. The drug encoders have different capacities, as well as different input representations and aggregation operations. The result should be attributed to these implemented models rather than to molecular graphs in general.
