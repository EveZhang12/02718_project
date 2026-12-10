# Understanding the fingerprint MLP

Model 2 is a multilayer perceptron (MLP) with separate encoders for cell expression and drug fingerprints. It tests whether learned neural features and nonlinear fusion improve on Ridge and XGBoost. The later GNN will replace the fingerprint drug encoder while using the same expression-encoder and prediction-head architectures.

## From a pair to a prediction

```mermaid
flowchart TD
    X["Expression: 5,000 values"] --> E["Expression encoder<br/>5,000 -> 256 -> 128"]
    F["Morgan fingerprint: 2,048 bits"] --> D["Drug encoder<br/>2,048 -> 256 -> 128"]
    E --> C["Concatenate learned embeddings<br/>128 + 128 = 256"]
    D --> C
    C --> H["Prediction head<br/>256 -> 128 -> 1"]
    H --> Y["Predicted log IC50"]
```

```math
e_c=E_\theta(x_c),\qquad g_d=D_\phi(f_d),\qquad \hat y_{c,d}=H_\psi([e_c,g_d]).
```

| Component | Layers |
|---|---|
| Expression encoder | Linear 5,000 to 256; ReLU; dropout; linear 256 to 128; ReLU |
| Drug encoder | Linear 2,048 to 256; ReLU; dropout; linear 256 to 128; ReLU |
| Prediction head | Concatenate to 256; linear 256 to 128; ReLU; dropout; linear 128 to 1 |

The two encoders have separate weights. Each 128-value embedding is learned from the response-prediction task; it is not a list of selected genes or fingerprint bits. All three components are trained jointly by backpropagation. The model has **1,903,617 trainable parameters**.

Expression-encoder weights are shared across drugs, but the nonlinear prediction head combines the expression embedding with each drug embedding. The effect of an expression change on the final prediction can therefore depend on the drug. This differs from our additive Ridge equation.

The final layer has no output activation, so predictions can take any real value, including valid negative log IC50 values. No additional target transformation is applied.

## Inputs and implementation

[mlp_model.py](../scripts/mlp_model.py) defines `ExpressionEncoder`, `PredictionHead`, and `FingerprintMLP`. The expression encoder and prediction head are small separate classes so the GNN can reuse their architectures later.

[train_mlp.py](../scripts/train_mlp.py) reads the same frozen feature registries and fixed response tables as the other models. For each minibatch, `cell_index` selects expression rows and `drug_index` selects fingerprint rows. Inputs enter the two encoders separately rather than being concatenated before the first layer. The 5,000-gene selection and scaling from team preprocessing are reused unchanged.

## Learning and tuning

Training minimizes mean squared error between predicted and observed log IC50. AdamW updates the weights using minibatch gradients with weight decay **0.0001**.

| Setting | Choice and purpose |
|---|---|
| Hidden and embedding widths | 256 and 128; a compact two-layer encoder for each input source |
| Learning rates compared | 0.001 and 0.0003; compare larger and smaller gradient-update steps |
| Dropout probabilities compared | 0.1 and 0.3; compare weaker and stronger hidden-activation regularization |
| Batch size | 256 response pairs |
| Epoch limit and patience | At most 200 full training passes; stop after 20 epochs without a new validation minimum |
| Selection seed | 718 |
| Final training seeds | 608, 718, 828 |
| Execution | PyTorch 2.5.1+cpu; 8 CPU threads; float32 model inputs and weights |

Dropout temporarily masks hidden activations during training. It is disabled during validation and final prediction; it does not permanently remove input genes or fingerprint bits. Weight decay constrains weight growth, while early stopping chooses a checkpoint using validation performance.

The four learning-rate/dropout combinations are fitted on all **35,095 training responses**. The lowest overall RMSE on all **6,183 validation responses** selects the configuration. Architecture widths, batch size, optimizer, and weight decay are fixed choices, not additional searched settings.

The best validation weights are restored for each fit. The selected seed-718 model is reused, and the same configuration is trained with seeds 608 and 828. Splits, preprocessing, and stopping rules stay fixed; each seed can choose a different best epoch. Models are not refitted on training plus validation.

An epoch is one pass through the training responses; a minibatch is one group used for a gradient update. `training_mse` in the history is the sample-weighted average of minibatch losses during that epoch, with dropout active. Validation RMSE is measured once at the end of the epoch with dropout disabled.

## Evaluation

After configurations and checkpoints are fixed, the models predict the GDSC2 test group and both primary CTRPv2 groups. The same 50-training-cell and 30-evaluation-cell reporting rule gives panels of 134, 65, and 71 drugs. This rule filters reporting, not model training.

Each seed is scored separately. The main summary reports mean and sample standard deviation (ddof=1) of macro RMSE and macro Spearman across the three seeds. Predictions are not averaged into an ensemble.

Per-seed RMSE confidence intervals use the shared 5,000-resample drug bootstrap with bootstrap seed 718. They describe drug variability for a fixed model; the across-seed standard deviation describes training randomness. Paired RMSE comparisons use drug-mean, Ridge, and the XGBoost model with the corresponding training seed.

The full MLP uses both expression and structure. The planned retrained drug-only and shuffled-expression controls will assess which improvement is attributable to expression. The model comparison itself establishes predictive performance, while those controls address input contribution.

See the [MLP result guide](../reports/mlp/README.md) for the selected configuration, actual training lengths, measurements, and file descriptions.
