"""Recompute focused heterogeneity, expression controls and matched response shifts."""
import argparse
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .data import Dataset, ROOT
from .train import load_model, predict
from .evaluate import METHODS, write_json
from .statistics import regression_metrics, paired_test, holm

CONTEXTS=['gdsc2_test','ctrp_heldout','ctrp_natural']


def analyze(output,refresh=False):
    output=Path(output)
    if output.exists() and not refresh:
        raise FileExistsError('Choose a new output directory.')
    output.mkdir(parents=True,exist_ok=refresh)
    torch.set_num_threads(4)
    data=Dataset()
    annotations=pd.read_csv(ROOT/'results/exploratory/drug_annotations.csv')
    cells=pd.read_csv(ROOT/'results/exploratory/cell_annotations.csv')
    control_rows=[];cell_rows=[];drug_rows=[];assignments=[];tissue_tests=[];drug_tests=[]
    for context in CONTEXTS:
        frame=pd.read_csv(ROOT/f'results/core/{context}/predictions.csv')
        panel=pd.read_csv(ROOT/f'results/core/{context}/per_drug_metrics.csv')
        selected=frame.loc[frame.drug_id.isin(panel.drug_id)].copy()
        for _,r in panel.iterrows():
            scores={m:r[f'{m}_rmse'] for m in METHODS[:3]}
            drug_rows.append({'context':context,'drug_id':r.drug_id,'best_model_rmse':min(scores,key=scores.get),**scores})
        for drug,g in selected.groupby('drug_id'):
            for a,b in itertools.combinations(METHODS,2):
                delta=(g.response-g[a])**2-(g.response-g[b])**2
                p,n=paired_test(delta)
                drug_tests.append({'context':context,'drug_id':drug,'first':a,'second':b,'n_cells':n,
                    'mean_squared_error_difference':delta.mean(),'raw_p':p})
        for cell,g in selected.groupby('cell_id'):
            if g.drug_id.nunique()<10:
                continue
            base=float(np.mean((g.response-g.drug_mean)**2))
            rec={'context':context,'cell_id':cell,'n_drugs':len(g)}
            for m in METHODS:
                mse=float(np.mean((g.response-g[m])**2))
                rec[m+'_rmse']=mse**.5
                rec[m+'_mse_skill_vs_drug_mean']=1-mse/base if base>0 else np.nan
            rec['best_model_rmse']=min(METHODS[:3],key=lambda m:rec[m+'_rmse'])
            cell_rows.append(rec)
        query=frame.merge(data.cells[['cell_id','cell_index']],on='cell_id',validate='many_to_one').merge(
            data.drugs[['drug_id','drug_index']],on='drug_id',validate='many_to_one')
        # Existing full/drug-only seeds and the additional shuffled-training seed.
        for variant,seeds in [('full',[718,1718,2718]),('drug_only',[718,1718,2718]),('shuffled',[718])]:
            for seed in seeds:
                path=ROOT/f'checkpoints/controls/{variant}_{seed}/best.pt'
                if variant=='full' and seed==718:
                    path=ROOT/'checkpoints/model2/best.pt'
                if not path.exists():
                    continue
                checkpoint=torch.load(path,map_location='cpu',weights_only=True)
                from .models import FingerprintExpressionMLP,FingerprintConfig
                model=FingerprintExpressionMLP(FingerprintConfig(**checkpoint['model_config']))
                model.load_state_dict(checkpoint['state_dict']);model.eval()
                expression=data.expression.clone()
                if variant=='drug_only':
                    expression.zero_()
                elif variant=='shuffled':
                    idx=np.sort(query.cell_index.unique())
                    permutation=np.random.default_rng(3718).permutation(idx)
                    expression[idx]=data.expression[permutation]
                    assignments.extend({'context':context,'target_cell_index':int(a),'source_cell_index':int(b)} for a,b in zip(idx,permutation))
                if variant=='drug_only':
                    # Compute once per drug: batch-dependent float32 roundoff must
                    # not create a spurious ranking for a cell-invariant model.
                    unique=query.drop_duplicates('drug_id')
                    unique_p=predict(model,'model2',data,unique.drop(columns='response'),expression=expression)
                    p=query.drug_id.map(dict(zip(unique.drug_id,unique_p))).to_numpy()
                else:
                    p=predict(model,'model2',data,query.drop(columns='response'),expression=expression)
                scored=query[['pair_id','cell_id','drug_id','response']].copy();scored['prediction']=p
                target=output/f'{context}_{variant}_{seed}_predictions.csv'
                scored.to_csv(target,index=False)
                scores=[]
                for drug,g in scored.loc[scored.drug_id.isin(panel.drug_id)].groupby('drug_id'):
                    scores.append({'drug_id':drug,**regression_metrics(g.response,g.prediction)})
                metrics=pd.DataFrame(scores)
                control_rows.append({'context':context,'variant':variant,'seed':seed,'n_drugs':len(metrics),
                    'macro_rmse':metrics.rmse.mean(),'macro_spearman':metrics.spearman.mean()})
        print(f'Analyzed {context}',flush=True)
    pd.DataFrame(control_rows).to_csv(output/'retrained_control_metrics.csv',index=False)
    pd.DataFrame(assignments).to_csv(output/'shuffled_evaluation_assignments.csv',index=False)
    per_cell=pd.DataFrame(cell_rows).merge(cells[['cell_id','cell_line_names','tissue']],on='cell_id',how='left',validate='many_to_one')
    per_cell.to_csv(output/'per_cell_metrics.csv',index=False)
    per_drug=pd.DataFrame(drug_rows).merge(annotations,on='drug_id',how='left',validate='many_to_one')
    per_drug.to_csv(output/'drug_model_winners.csv',index=False)
    for row,p in zip(drug_tests,holm([r['raw_p'] for r in drug_tests],len(drug_tests))):
        row['holm_p']=p
    per_drug_tests=pd.DataFrame(drug_tests).merge(annotations[['drug_id','drug_name']],on='drug_id',validate='many_to_one')
    per_drug_tests.to_csv(output/'per_drug_exploratory_tests.csv',index=False)
    candidates=per_drug_tests.loc[per_drug_tests.context.isin(['ctrp_heldout','ctrp_natural']) & per_drug_tests['first'].eq('model2') & per_drug_tests['second'].eq('model3')]
    stable=candidates.groupby('drug_id').filter(lambda g:len(g)==2 and (g.holm_p<.05).all() and np.sign(g.mean_squared_error_difference).nunique()==1)
    stable.to_csv(output/'replicated_drug_differences.csv',index=False)
    tissue_rows=[]
    for (context,tissue),g in per_cell.groupby(['context','tissue']):
        if len(g)<10 or tissue=='Unmapped':
            continue
        row={'context':context,'tissue':tissue,'n_cells':len(g)}
        for m in METHODS[:3]:
            values=g[m+'_mse_skill_vs_drug_mean'].to_numpy()
            rng=np.random.default_rng(4718)
            boot=values[rng.integers(0,len(g),size=(1000,len(g)))].mean(1)
            lo,hi=np.quantile(boot,[.025,.975])
            row[m+'_skill']=values.mean();row[m+'_ci_lower']=lo;row[m+'_ci_upper']=hi
        tissue_rows.append(row)
        for a,b in itertools.combinations(METHODS[:3],2):
            delta=g[a+'_mse_skill_vs_drug_mean']-g[b+'_mse_skill_vs_drug_mean']
            p,n=paired_test(delta)
            tissue_tests.append({'context':context,'tissue':tissue,'first':a,'second':b,'n_cells':n,'skill_difference':delta.mean(),'raw_p':p})
    adjusted=holm([r['raw_p'] for r in tissue_tests],len(tissue_tests))
    for r,p in zip(tissue_tests,adjusted):
        r['holm_p']=p
    pd.DataFrame(tissue_rows).to_csv(output/'tissue_skill.csv',index=False)
    pd.DataFrame(tissue_tests).to_csv(output/'tissue_tests.csv',index=False)
    paired=pd.read_csv(ROOT/'results/core/matched_transfer/identical_pair_predictions.csv')
    panel=pd.read_csv(ROOT/'results/core/matched_transfer/per_drug_metrics.csv').drug_id
    decomposition=[]
    for drug,g in paired.loc[paired.drug_id.isin(panel)].groupby('drug_id'):
        shift=(g.response_ctrp-g.response_gdsc).to_numpy()
        rec={'drug_id':drug,'n_pairs':len(g),'mean_label_shift':shift.mean(),'label_disagreement_mse':np.mean(shift**2)}
        for m in METHODS:
            e=(g[m+'_gdsc']-g.response_gdsc).to_numpy()
            inc=np.mean((g[m+'_ctrp']-g.response_ctrp)**2)-np.mean(e**2)
            alignment=-2*np.mean(e*shift)
            if not np.isclose(inc,np.mean(shift**2)+alignment,atol=1e-10):
                raise AssertionError('Matched MSE identity failed.')
            rec[m+'_mse_increase']=inc;rec[m+'_error_shift_alignment']=alignment
        decomposition.append(rec)
    pd.DataFrame(decomposition).merge(annotations,on='drug_id').to_csv(output/'matched_error_decomposition.csv',index=False)
    write_json(output/'analysis_metadata.json',{'primary_contexts':CONTEXTS,
        'controls':'All three full/drug-only seeds; one post-hoc shuffled-training seed',
        'shuffled_evaluation_seed':3718,'tissue_bootstrap_seed':4718,'tissue_bootstrap_replicates':1000,
        'tissue_test_family':len(tissue_tests),'per_drug_test_family':len(drug_tests),
        'replicated_external_drug_differences':stable.drug_id.nunique(),'minimum_drugs_per_cell':10,'minimum_cells_per_tissue':10,
        'interpretation':'Exploratory post-hoc analyses. Cell drug panels vary. Intervals condition on fixed models and observed panels.'})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--refresh',action='store_true',help='Refresh only this generated analysis directory; checkpoints are unchanged.')
    args=parser.parse_args();analyze(args.output,args.refresh)
