"""Reproduce matched drug classes, frozen-profile permutations and interaction contrasts."""
import argparse
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import torch
from .data import Dataset,ROOT
from .train import load_model,predict
from .statistics import evaluate_panel,regression_metrics
from .evaluate import METHODS,write_json


def diagnostics(output,rebuild_grids=False):
    output=Path(output)
    if output.exists():raise FileExistsError('Output directory must be new.')
    output.mkdir(parents=True)
    torch.set_num_threads(4)
    data=Dataset()
    grid_path=ROOT/'results/exploratory/frozen_prediction_grids.npz'
    if rebuild_grids:
        ci=np.repeat(np.arange(len(data.cells)),len(data.drugs))
        di=np.tile(np.arange(len(data.drugs)),len(data.cells))
        query=pd.DataFrame({'cell_index':ci,'drug_index':di,'cell_id':data.cells.cell_id.to_numpy()[ci],
                            'drug_id':data.drugs.drug_id.to_numpy()[di]})
        grids={}
        for m in METHODS[:3]:
            model=load_model(m,ROOT/'checkpoints'/m/('best.npz' if m=='model1' else 'best.pt'),data)
            grids[m]=predict(model,m,data,query).reshape(len(data.cells),len(data.drugs))
        means=data.rows('train').groupby('drug_id').response.mean()
        grids['drug_mean']=np.tile(data.drugs.drug_id.map(means).to_numpy(),(len(data.cells),1))
        np.savez_compressed(output/'rebuilt_prediction_grids.npz',**grids)
    else:
        grids=np.load(grid_path,allow_pickle=False)
    permutation_rows=[];structure=[]
    for context in ['gdsc2_test','ctrp_heldout','ctrp_natural']:
        frame=pd.read_csv(ROOT/f'results/core/{context}/predictions.csv')
        ids=pd.read_csv(ROOT/f'results/core/{context}/per_drug_metrics.csv').drug_id
        f=frame.loc[frame.drug_id.isin(ids)].merge(data.cells[['cell_id','cell_index']],on='cell_id').merge(data.drugs[['drug_id','drug_index']],on='drug_id')
        cell_ids=np.sort(f.cell_index.unique());drug_ids=np.sort(f.drug_index.unique())
        mapping={v:i for i,v in enumerate(cell_ids)}
        rng=np.random.default_rng(281128)
        permutations=np.array([rng.permutation(cell_ids) for _ in range(200)])
        for m in METHODS[:3]:
            rmse=[];rho=[];original_rmse=[];original_rho=[]
            for drug,g in f.groupby('drug_id'):
                ci=g.cell_index.to_numpy();di=g.drug_index.to_numpy();y=g.response.to_numpy()
                sampled=grids[m][permutations[:,[mapping[c] for c in ci]],di[None,:]]
                original=regression_metrics(y,g[m])
                original_rmse.append(original['rmse']);original_rho.append(original['spearman'])
                rmse.append(np.sqrt(np.mean((y[None,:]-sampled)**2,axis=1)))
                ry=rankdata(y)-(len(y)+1)/2;rp=rankdata(sampled,axis=1)-(len(y)+1)/2
                denominator=np.sqrt(np.sum(ry**2)*np.sum(rp**2,axis=1))
                rho.append(np.divide(rp@ry,denominator,out=np.full(200,np.nan),where=denominator>0))
            pr=np.mean(rmse,axis=0);ps=np.nanmean(rho,axis=0)
            permutation_rows.append({'context':context,'method':m,'n_drugs':len(ids),'n_cells':len(cell_ids),'permutations':200,
                'original_macro_rmse':np.mean(original_rmse),'permuted_macro_rmse_mean':pr.mean(),
                'permuted_rmse_p025':np.quantile(pr,.025),'permuted_rmse_p975':np.quantile(pr,.975),
                'rmse_reliance_increase':pr.mean()-np.mean(original_rmse),
                'original_macro_spearman':np.mean(original_rho),'permuted_macro_spearman_mean':np.mean(ps),
                'permuted_rho_p025':np.quantile(ps,.025),'permuted_rho_p975':np.quantile(ps,.975)})
            grid=grids[m][np.ix_(cell_ids,drug_ids)].astype(float)
            centered=grid-grid.mean(0)[None,:]-grid.mean(1)[:,None]+grid.mean()
            correlation=np.corrcoef(rankdata(grid,axis=0).T)
            structure.append({'context':context,'method':m,'n_cells':len(cell_ids),'n_drugs':len(drug_ids),
                'two_way_interaction_fraction_total':np.sum(centered**2)/np.sum((grid-grid.mean())**2),
                'two_way_interaction_fraction_within_drug':np.sum(centered**2)/np.sum((grid-grid.mean(0))**2),
                'mean_cross_drug_cell_rank_correlation':np.nanmean(correlation[np.triu_indices(len(drug_ids),1)]),
                'max_abs_interaction':np.max(abs(centered))})
    pd.DataFrame(permutation_rows).to_csv(output/'frozen_expression_permutation.csv',index=False)
    pd.DataFrame(structure).to_csv(output/'prediction_interaction_diagnostics.csv',index=False)
    paired=pd.read_csv(ROOT/'results/core/matched_transfer/identical_pair_predictions.csv')
    panel=pd.read_csv(ROOT/'results/core/matched_transfer/per_drug_metrics.csv').drug_id
    paired=paired.loc[paired.drug_id.isin(panel)].copy()
    annotation=pd.read_csv(ROOT/'results/exploratory/drug_annotations.csv')
    classes=[]
    for pathway,g in annotation.loc[annotation.drug_id.isin(panel)].groupby('pathway'):
        if len(g)<3 or pathway in ['Unmapped','Other','Unclassified']:continue
        selected=paired.loc[paired.drug_id.isin(g.drug_id)]
        definitions={m+'_'+s:('response_'+s,m+'_'+s) for m in METHODS for s in ['gdsc','ctrp']}
        r=evaluate_panel(selected,set(g.drug_id),definitions,replicates=1000,seed=281128,
            contrasts=[(m+'_ctrp',m+'_gdsc') for m in METHODS])
        for row in r['contrasts'].to_dict('records'):
            classes.append({'pathway':pathway,'n_drugs':len(g),'n_pairs':len(selected),
                'method':row['first'].rsplit('_',1)[0],'rmse_increase':row['rmse_difference'],
                'rmse_increase_ci95':row['rmse_difference_ci95'],'spearman_change':row['spearman_difference'],
                'spearman_change_ci95':row['spearman_difference_ci95']})
    pd.DataFrame(classes).to_csv(output/'matched_pathway_transfer.csv',index=False)
    # Sample rectangles using availability only; no selection based on response values.
    cell_ids=sorted(paired.cell_id.unique());drug_ids=sorted(paired.drug_id.unique())
    available=paired.pivot(index='cell_id',columns='drug_id',values='response_gdsc').reindex(index=cell_ids,columns=drug_ids).notna().to_numpy()
    pairs=[]
    for a,b in itertools.combinations(range(len(cell_ids)),2):
        shared=np.flatnonzero(available[a]&available[b])
        if len(shared)>=2:pairs.append((a,b,shared))
    rng=np.random.default_rng(281128);rectangles=set()
    while len(rectangles)<10000:
        a,b,shared=pairs[rng.integers(len(pairs))];d,e=sorted(rng.choice(shared,2,replace=False))
        rectangles.add((a,b,int(d),int(e)))
    a,b,d,e=np.array(sorted(rectangles)).T
    detail=pd.DataFrame({'cell_id_a':np.array(cell_ids)[a],'cell_id_b':np.array(cell_ids)[b],
        'drug_id_a':np.array(drug_ids)[d],'drug_id_b':np.array(drug_ids)[e]})
    counts=np.random.default_rng(281129).multinomial(len(cell_ids),np.full(len(cell_ids),1/len(cell_ids)),size=1000)
    weights=(counts[:,a]*counts[:,b]).astype(float);weights/=weights.sum(axis=1,keepdims=True)
    records=[]
    for screen in ['gdsc','ctrp']:
        grid=paired.pivot(index='cell_id',columns='drug_id',values='response_'+screen).reindex(index=cell_ids,columns=drug_ids).to_numpy()
        target=grid[a,d]-grid[b,d]-grid[a,e]+grid[b,e]
        detail['observed_interaction_'+screen]=target;base=np.mean(target**2)
        for m in METHODS[:3]:
            grid=paired.pivot(index='cell_id',columns='drug_id',values=m+'_'+screen).reindex(index=cell_ids,columns=drug_ids).to_numpy()
            pred=grid[a,d]-grid[b,d]-grid[a,e]+grid[b,e]
            if m=='model1':
                assert np.max(abs(pred))<1e-10
                pred[:]=0
            detail[m+'_interaction_'+screen]=pred
            delta=(target-pred)**2-target**2;ci=np.quantile(weights@delta,[.025,.975])
            score=regression_metrics(target,pred)
            records.append({'screen':screen,'method':m,'n_rectangles':len(a),'n_cells':len(cell_ids),'n_drugs':len(drug_ids),
                'interaction_rmse':score['rmse'],'zero_interaction_rmse':np.sqrt(base),
                'mse_skill_vs_zero_interaction':1-np.mean((target-pred)**2)/base,'spearman':score['spearman'],
                'mse_difference_vs_zero':delta.mean(),'mse_difference_ci_lower':ci[0],'mse_difference_ci_upper':ci[1]})
    detail.to_csv(output/'interaction_rectangles.csv',index=False)
    pd.DataFrame(records).to_csv(output/'interaction_rectangle_summary.csv',index=False)
    write_json(output/'diagnostic_metadata.json',{'rebuild_grids':rebuild_grids,'permutations':200,
        'profile_seed':281128,'class_bootstrap_replicates':1000,'class_bootstrap_seed':281128,
        'rectangle_seed':281128,'rectangle_bootstrap_seed':281129,'n_rectangles':10000,
        'note':'Post-hoc diagnostics; no external model tuning. Permutation quantiles are not confidence intervals. Rectangles are dependent.'})
    print('Reproduced frozen-profile, class-transfer and four-pair interaction diagnostics.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--rebuild-grids',action='store_true')
    args=parser.parse_args();diagnostics(args.output,args.rebuild_grids)
