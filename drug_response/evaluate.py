"""Evaluate frozen predictions or generate new predictions without external tuning."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .data import Dataset, ROOT
from .train import load_model, predict
from .statistics import evaluate_panel, holm, paired_test, regression_metrics

METHODS = ['model1','model2','model3','drug_mean']
GROUPS = {'ctrp_heldout':'heldout_shared_cells','ctrp_natural':'naturally_new_cells',
          'ctrp_training_seen':'training_seen_cells','ctrp_validation_seen':'validation_seen_cells',
          'ctrp_qc_excluded':'QC_excluded_GDSC_cells'}


def clean(value):
    if isinstance(value,dict):
        return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [clean(v) for v in value]
    if isinstance(value,np.integer):
        return int(value)
    if isinstance(value,(float,np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def write_json(path,value):
    Path(path).write_text(json.dumps(clean(value),indent=2,allow_nan=False)+'\n',encoding='utf-8')


def make_predictions(data, rows, models, means):
    query=rows.drop(columns='response')
    frame=rows[['pair_id','cell_id','drug_id','response']].copy()
    for method,model in models.items():
        frame[method]=predict(model,method,data,query)
    frame['drug_mean']=frame.drug_id.map(means)
    return frame


def evaluate(output, reinfer=False, replicates=1000):
    output=Path(output)
    if output.exists():
        raise FileExistsError('Output directory must be new.')
    output.mkdir(parents=True)
    torch.set_num_threads(4)
    data=Dataset()
    training=data.rows('train')
    train_counts=training.groupby('drug_id').cell_id.nunique()
    frames={}
    if reinfer:
        models={m:load_model(m,ROOT/'checkpoints'/m/('best.npz' if m=='model1' else 'best.pt'),data) for m in METHODS[:3]}
        means=training.groupby('drug_id').response.mean()
        for name,split in [('gdsc2_training','train'),('gdsc2_validation','validation'),('gdsc2_test','test')]:
            frames[name]=make_predictions(data,data.rows(split),models,means)
        external=data.rows('external')
        for name,group in GROUPS.items():
            frames[name]=make_predictions(data,external.loc[external.evaluation_group.eq(group)],models,means)
    else:
        for name in ['gdsc2_training','gdsc2_validation','gdsc2_test',*GROUPS]:
            frames[name]=pd.read_csv(ROOT/f'results/core/{name}/predictions.csv')
    # Matched comparisons require identical pairs and identical fixed predictions.
    merged=frames['gdsc2_test'].merge(frames['ctrp_heldout'],on=['cell_id','drug_id'],suffixes=('_gdsc','_ctrp'),validate='one_to_one')
    counts=merged.groupby('drug_id').cell_id.nunique()
    matched_panel=counts.index[(counts>=30)&(train_counts.reindex(counts.index).fillna(0)>=50)].tolist()
    matched=merged.loc[merged.drug_id.isin(matched_panel)].copy()
    for m in METHODS:
        if not np.allclose(matched[m+'_gdsc'],matched[m+'_ctrp'],atol=2e-6,rtol=0):
            raise ValueError('Matched fixed predictions differ across screens.')
    for context,suffix in [('matched_gdsc2','gdsc'),('matched_ctrp','ctrp')]:
        keep=['cell_id','drug_id']+[f'{c}_{suffix}' for c in ['pair_id','response',*METHODS]]
        frames[context]=matched[keep].rename(columns={f'{c}_{suffix}':c for c in ['pair_id','response',*METHODS]})
    summary=[]; tests=[]; contrasts=[]
    primary=['gdsc2_test','ctrp_heldout','ctrp_natural']
    for context,frame in frames.items():
        folder=output/context;folder.mkdir()
        frame.to_csv(folder/'predictions.csv',index=False)
        count=frame.groupby('drug_id').cell_id.nunique()
        panel=count.index[(count>=30)&(train_counts.reindex(count.index).fillna(0)>=50)].tolist()
        if context.startswith('gdsc2_') and context!='gdsc2_test':
            panel=[]
        result=evaluate_panel(frame,panel,{m:('response',m) for m in METHODS},replicates=replicates,seed=1718)
        result['per_drug'].to_csv(folder/'per_drug_metrics.csv',index=False)
        result['per_drug_contrasts'].to_csv(folder/'per_drug_paired_intervals.csv',index=False)
        for record in result['summary']:
            summary.append({'context':context,'aggregation':'per_drug_macro',**record})
        for m in METHODS:
            summary.append({'context':context,'aggregation':'pooled','method':m,**regression_metrics(frame.response,frame[m])})
        for row in result['contrasts'].to_dict('records'):
            contrasts.append({'context':context,**row})
        if context in primary:
            for first,second in itertools.combinations(METHODS,2):
                for metric in ['rmse','spearman']:
                    per=result['per_drug']
                    delta=per[f'{first}_{metric}']-per[f'{second}_{metric}']
                    p,n=paired_test(delta)
                    tests.append({'context':context,'first':first,'second':second,'metric':metric,'raw_p':p,'n_paired_drugs':n})
        print(f'{context}: {len(frame)} pairs; {len(panel)} reporting-panel drugs',flush=True)
    folder=output/'matched_transfer';folder.mkdir()
    merged.to_csv(folder/'identical_pair_predictions.csv',index=False)
    definitions={f'{m}_{s}':(f'response_{s}',f'{m}_{s}') for m in METHODS for s in ['ctrp','gdsc']}
    transfer=evaluate_panel(merged,matched_panel,definitions,replicates=replicates,seed=1718,
                            contrasts=[(m+'_ctrp',m+'_gdsc') for m in METHODS])
    transfer['per_drug'].to_csv(folder/'per_drug_metrics.csv',index=False)
    transfer['per_drug_contrasts'].to_csv(folder/'per_drug_transfer_intervals.csv',index=False)
    for m in METHODS:
        for metric in ['rmse','spearman']:
            per=transfer['per_drug']
            p,n=paired_test(per[f'{m}_ctrp_{metric}']-per[f'{m}_gdsc_{metric}'])
            tests.append({'context':'matched_transfer','first':m+'_ctrp','second':m+'_gdsc','metric':metric,'raw_p':p,'n_paired_drugs':n})
    assert len(tests)==44
    adjusted=holm([r['raw_p'] for r in tests],44)
    for row,p in zip(tests,adjusted):
        row['holm_p']=p
    pd.DataFrame(summary).to_csv(output/'metrics_summary.csv',index=False)
    pd.DataFrame(tests).to_csv(output/'joint_hypothesis_tests.csv',index=False)
    pd.DataFrame(contrasts).to_csv(output/'paired_comparisons.csv',index=False)
    write_json(output/'evaluation_metadata.json',{'bootstrap_replicates':replicates,'seed':1718,'reinference':reinfer,
        'train_cell_floor':50,'evaluation_cell_floor':30,'joint_test_family':44,'matched_panel_drugs':len(matched_panel),
        'matched_panel_pairs':len(matched),'all_matched_pairs':len(merged),
        'note':'No model selection, target recalibration or external-data tuning. Bootstrap intervals condition on frozen weights.'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--reinfer',action='store_true')
    p.add_argument('--replicates',type=int,default=1000)
    a=p.parse_args()
    evaluate(a.output,a.reinfer,a.replicates)
