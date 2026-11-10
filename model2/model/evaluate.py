"""Independent GDSC2 evaluation after full training: tables, per-drug metrics, and paired cell-line bootstrap intervals.

This module neither selects nor updates the model. CTRPv2 is reserved for subsequent external evaluation.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import torch

from .data import Model2Data
from .metrics import regression_metrics, per_drug_metrics
from .train import digest, load_checkpoint, predict


def finite_mean(values):
    """Keep undefined correlations missing and report the number of drugs with defined correlations separately."""
    x=np.asarray(values,dtype=float)
    return float(x[np.isfinite(x)].mean()) if np.isfinite(x).any() else None


def weighted_ranks(values, weights):
    """Compute exact average ranks for frequency-weighted samples, including ties and zero weights."""
    order=np.argsort(values,kind="stable")
    sorted_values=np.asarray(values)[order]
    starts=np.r_[0,np.flatnonzero(sorted_values[1:]!=sorted_values[:-1])+1]
    group_counts=np.add.reduceat(weights[:,order],starts,axis=1)
    ranks=np.cumsum(group_counts,axis=1)-(group_counts-1)/2
    inverse=np.empty(len(values),dtype=int)
    inverse[order]=np.repeat(np.arange(len(starts)),np.diff(np.r_[starts,len(values)]))
    return ranks[:,inverse]


def weighted_spearman(y,p,weights):
    """Each row is one resample; results equal Spearman correlation after explicitly repeating observations."""
    n=weights.sum(1)
    center=(n+1)/2
    ry=weighted_ranks(y,weights)-center[:,None]
    rp=weighted_ranks(p,weights)-center[:,None]
    numerator=(weights*ry*rp).sum(1)
    denominator=np.sqrt((weights*ry**2).sum(1)*(weights*rp**2).sum(1))
    valid=(n>=3)&(denominator>0)
    result=np.full(len(weights),np.nan)
    np.divide(numerator,denominator,out=result,where=valid)
    return result


def interval(values):
    x=np.asarray(values,dtype=float)
    x=x[np.isfinite(x)]
    return [float(v) for v in np.quantile(x,[.025,.975])] if len(x) else [None,None]


def paired_cell_bootstrap(frame,panel_ids,replicates=1000,seed=1718):
    """Resample whole cell lines, using the same multiplicity across all drugs and both methods."""
    if replicates<1:
        raise ValueError("The number of bootstrap replicates must be positive")
    cells=np.asarray(sorted(frame.cell_id.unique()))
    rng=np.random.default_rng(seed)
    # Multinomial counts represent len(cells) draws with replacement without copying the response table.
    counts=rng.multinomial(len(cells),np.full(len(cells),1/len(cells)),size=replicates)
    mapping={cell:i for i,cell in enumerate(cells)}
    model_rmse,base_rmse,rho=[],[],[]
    records=[]
    for drug in sorted(panel_ids):
        group=frame.loc[frame.drug_id.eq(drug)]
        weights=counts[:,[mapping[c] for c in group.cell_id]]
        n=weights.sum(1)
        y,p,b=[group[c].to_numpy(float) for c in ["response","prediction","baseline"]]
        with np.errstate(divide="ignore",invalid="ignore"):
            mr=np.sqrt((weights*(y-p)**2).sum(1)/n)
            br=np.sqrt((weights*(y-b)**2).sum(1)/n)
        sr=weighted_spearman(y,p,weights)
        model_rmse.append(mr);base_rmse.append(br);rho.append(sr)
        records.append({"drug_id":drug,"n_test_cells":len(group),
                        "model_rmse_ci_lower":interval(mr)[0],"model_rmse_ci_upper":interval(mr)[1],
                        "model_spearman_ci_lower":interval(sr)[0],"model_spearman_ci_upper":interval(sr)[1],
                        "rmse_difference_ci_lower":interval(mr-br)[0],"rmse_difference_ci_upper":interval(mr-br)[1],
                        "valid_spearman_bootstrap_replicates":int(np.isfinite(sr).sum())})
    if not records:
        raise ValueError("The reporting panel is empty; per-drug confidence intervals cannot be computed")
    mr,br,sr=map(np.asarray,[model_rmse,base_rmse,rho])
    # Keep the reporting panel fixed; never select drugs by prediction performance within a resample.
    summary={"bootstrap_replicates":replicates,"seed":seed,"n_cells":len(cells),"n_panel_drugs":len(panel_ids),
             "model_macro_rmse_ci95":interval(np.mean(mr,axis=0)),
             "baseline_macro_rmse_ci95":interval(np.mean(br,axis=0)),
             "macro_rmse_difference_ci95":interval(np.mean(mr-br,axis=0)),
             "model_macro_spearman_ci95":interval(np.nanmean(sr,axis=0)),
             "explanation":"Percentile intervals from paired cell-line resampling of fixed trained models; variation across training seeds is not included."}
    return pd.DataFrame(records),summary


PER_DRUG_COLUMNS={"drug_id":"drug_id","n":"n_evaluation_cells","rmse":"rmse",
             "spearman":"spearman","spearman_undefined_reason":"spearman_undefined_reason",
             "n_training_cells":"n_training_cells","count_floor_met":"count_floor_met"}
REASONS={"fewer_than_3_observations":"Fewer than 3 observations","constant_target":"Constant target",
         "constant_prediction":"Constant prediction"}


def evaluate(run_dir,data,replicates=1000):
    run_dir=Path(run_dir)
    training=json.loads((run_dir/"metrics.json").read_text(encoding="utf-8"))
    if training["smoke_test_only"] or training["train_config"]["train_limit"] is not None:
        raise ValueError("Formal evaluation requires the full training split, not a smoke-test model")
    if training["train_config"]["validation_limit"] is not None:
        raise ValueError("Formal model selection must use the full frozen validation split")
    model=load_checkpoint(run_dir/"best.pt",data)
    checkpoint=torch.load(run_dir/"best.pt",map_location="cpu",weights_only=True)
    if checkpoint["epoch"]!=training["selected_epoch"]:
        raise ValueError("The selected checkpoint is inconsistent with the training record")
    output=run_dir/"evaluation"
    output.mkdir(exist_ok=False)
    train,val=data.development_rows()
    # The model is now fixed; training and checks above do not open held-out test response labels.
    test=data.shared.rows("test")
    test_ids=set(data.shared.cells.loc[data.shared.cells.split.eq("test"),"cell_id"])
    if (set(test.cell_id)!=test_ids or test_ids&(set(train.cell_id)|set(val.cell_id))
            or not set(test.drug_id)<=set(train.drug_id) or test.duplicated(["cell_id","drug_id"]).any()):
        raise ValueError("The test partition is inconsistent with the frozen split")
    counts=train.groupby("drug_id").cell_id.nunique().to_dict()
    means=train.groupby("drug_id").response.mean()
    coverage=pd.read_csv(data.shared.root/"per_drug_coverage.csv")
    panel_ids=set(coverage.loc[coverage.internal_count_panel,"drug_id"])
    tables={};per_drug={}; summaries=[]
    for name,rows in [("training",train),("validation",val),("test",test)]:
        if name=="validation":
            saved=pd.read_csv(run_dir/"validation_predictions.csv")
            if not saved.pair_id.equals(rows.pair_id):
                raise ValueError("Saved validation predictions have a different row order from the frozen records")
            p=saved.prediction.to_numpy()
        else:
            p=predict(model,data,rows,batch_size=256).prediction.to_numpy()
        frame=rows[["pair_id","cell_id","drug_id","response"]].copy()
        frame["prediction"]=p
        frame["baseline"]=rows.drug_id.map(means).to_numpy()
        if not np.isfinite(frame[["response","prediction","baseline"]]).all().all():
            raise ValueError("Evaluation records contain nonfinite values")
        tables[name]=frame
        frame.rename(columns={"pair_id":"pair_id","cell_id":"cell_id","drug_id":"drug_id",
                              "response":"observed_log_ic50","prediction":"predicted_log_ic50",
                              "baseline":"training_drug_mean_log_ic50"}).to_csv(output/f"{name}_predictions.csv",index=False,encoding="utf-8-sig")
        md=per_drug_metrics(rows,p,counts)
        bd=per_drug_metrics(rows,frame.baseline.to_numpy(),counts)
        per_drug[name]=(md,bd)
        for label,table in [("model2",md),("Drug-mean baseline",bd)]:
            cn=table.copy()
            cn["spearman_undefined_reason"]=cn.spearman_undefined_reason.map(REASONS).fillna("")
            cn.rename(columns=PER_DRUG_COLUMNS).to_csv(output/f"{name}_{label}_per_drug_metrics.csv",index=False,encoding="utf-8-sig")
        for label,pred in [("Model 2 fingerprint MLP",p),("Training drug-mean baseline",frame.baseline)]:
            scores=regression_metrics(rows.response,pred)
            summaries.append({"dataset":name,"aggregation":"pooled","model":label,"n_records":len(rows),
                              "n_cell_lines":rows.cell_id.nunique(),"n_drugs":rows.drug_id.nunique(),
                              "RMSE":scores["rmse"],"Spearman":scores["spearman"]})
    model_drugs,base_drugs=per_drug["test"]
    joined=model_drugs.merge(base_drugs,on="drug_id",suffixes=("_model","_baseline"),validate="one_to_one")
    panel=joined.loc[joined.drug_id.isin(panel_ids)].copy()
    if len(panel)!=len(panel_ids):
        raise ValueError("Evaluated drugs do not match the prespecified reporting panel")
    panel["rmse_difference"]=panel.rmse_model-panel.rmse_baseline
    delta=panel.rmse_difference.to_numpy()
    signed=wilcoxon(delta,alternative="two-sided",zero_method="wilcox") if np.any(delta!=0) else None
    ci,bootstrap=paired_cell_bootstrap(tables["test"],panel_ids,replicates)
    paired=panel[["drug_id","n_model","rmse_model","rmse_baseline","rmse_difference","spearman_model"]].rename(
        columns={"drug_id":"drug_id","n_model":"n_test_cells","rmse_model":"model_rmse",
                 "rmse_baseline":"baseline_rmse","rmse_difference":"rmse_difference",
                 "spearman_model":"model_spearman"})
    paired=paired.merge(ci,on=["drug_id","n_test_cells"],validate="one_to_one")
    paired.to_csv(output/"fixed_panel_per_drug_results_with_confidence_intervals.csv",index=False,encoding="utf-8-sig")
    for label,table in [("Model 2 fingerprint MLP",model_drugs),("Training drug-mean baseline",base_drugs)]:
        restricted=table.loc[table.drug_id.isin(panel_ids)]
        summaries.append({"dataset":"test","aggregation":"fixed_panel_per_drug_macro_average","model":label,
                          "n_records":int(restricted.n.sum()),"n_cell_lines":test.cell_id.nunique(),"n_drugs":len(restricted),
                          "RMSE":finite_mean(restricted.rmse),"Spearman":finite_mean(restricted.spearman)})
    summary=pd.DataFrame(summaries)
    summary.rename(columns={"RMSE":"rmse","Spearman":"spearman"}).to_csv(
        output/"metrics_summary.csv",index=False,encoding="utf-8-sig")
    result={"selected_epoch":training["selected_epoch"],"epochs_completed":training["epochs_completed"],
            "python_executable":__import__('sys').executable,"checkpoint_sha256":digest(run_dir/"best.pt"),
            "evaluation_code_sha256":digest(__file__),"test_response_sha256":digest(data.shared.root/"GDSC2_test.csv"),
            "external_label_policy":"CTRPv2 external response tables were not loaded; test metrics are not used to modify the model.",
            "summary":summary.where(pd.notna(summary),None).to_dict(orient="records"),
            "fixed_panel":{"n_drugs":len(panel),"model_macro_rmse":finite_mean(panel.rmse_model),
                        "baseline_macro_rmse":finite_mean(panel.rmse_baseline),
                        "macro_rmse_difference":float(delta.mean()),
                        "model_macro_spearman":finite_mean(panel.spearman_model),
                        "n_drugs_with_defined_model_spearman":int(panel.spearman_model.notna().sum()),
                        "n_drugs_with_lower_model_rmse":int((delta<0).sum()),"n_drugs_with_higher_model_rmse":int((delta>0).sum())},
            "paired_cell_bootstrap":bootstrap,
            "across_drug_paired_test":{"method":"Two-sided paired Wilcoxon signed-rank test","statistic":float(signed.statistic) if signed else 0.,
                              "raw_p_value":float(signed.pvalue) if signed else 1.,
                              "holm_adjusted_p_value":float(signed.pvalue) if signed else 1.,
                              "n_prespecified_tests":1,"explanation":"There is one prespecified comparison, so the adjusted p-value equals the raw value. Future multiple-model comparisons require joint correction."},
            "glossary":{"RMSE":"Root mean squared error, in the same units as log IC50; lower is better.",
                        "Spearman":"Spearman rank correlation; per-drug values compare sensitivity ordering across cell lines.",
                        "macro_average":"Compute each drug's metric first, then average equally across drugs; this differs from pooling all records.",
                        "Drug-mean baseline":"Predict each drug's mean training response without expression. Predictions are constant within a drug, so per-drug Spearman is undefined.",
                        "confidence_interval":"Percentile 95% intervals from cell-line resampling; these are not clinical prediction intervals for individual patients."}}
    # Convert NaN values retained in pandas float columns to null before writing standards-compliant JSON.
    def clean(value):
        if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
        if isinstance(value,list):return [clean(v) for v in value]
        if isinstance(value,float) and not np.isfinite(value):return None
        return value
    result=clean(result)
    (output/"evaluation_results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(result["fixed_panel"],ensure_ascii=False,indent=2),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,required=True,help="Independent output directory of a completed full training run")
    parser.add_argument("--data-root",type=Path,default=Path(__file__).resolve().parents[1]/"data/shared_data_v1")
    parser.add_argument("--bootstrap",type=int,default=1000,help="Number of cell-line bootstrap replicates")
    args=parser.parse_args()
    evaluate(args.run_dir,Model2Data(args.data_root),args.bootstrap)


if __name__=="__main__":
    main()
