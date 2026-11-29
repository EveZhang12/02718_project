"""Independently check the portable bundle, historical predictions and numeric refactoring."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .data import Dataset, ROOT, digest
from .evaluate import METHODS, GROUPS, write_json
from .statistics import regression_metrics, holm, paired_test, weighted_spearman
from .train import load_model, predict


def verify(output=ROOT/'verification/verification.json', reinfer_all=False):
    torch.set_num_threads(4)
    data=Dataset()
    checks=[]
    def check(name,condition,detail=None):
        checks.append({'name':name,'passed':bool(condition),'detail':detail})
        if not condition:
            raise AssertionError(f'{name}: {detail}')
    manifest=json.loads((ROOT/'provenance/source_manifest.json').read_text(encoding='utf-8'))
    for item in manifest['copied_or_filtered_assets']:
        if 'sha256' in item:
            check('asset hash: '+item['destination'],digest(ROOT/item['destination'])==item['sha256'])
    frames={}
    splits={s:data.rows(s) for s in ['train','validation','test']}
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        check(f'cell separation: {a}/{b}',not set(splits[a].cell_id)&set(splits[b].cell_id))
    raw=np.load(data.root/'expression_log2_tpm_all_genes.npz',allow_pickle=False)
    prep=np.load(data.root/'expression_preprocessor.npz',allow_pickle=False)
    check('all-gene cell registry',np.array_equal(raw['cell_ids'],data.cells.cell_id))
    # Confirm the train-only mean/variance fit, rather than trusting its description.
    train_index=np.sort(splits['train'].cell_index.unique())
    source=raw['X'][train_index].astype(np.float64)
    means=source.mean(0);variance=source.var(0)
    genes=raw['genes']
    order=np.lexsort((genes,-variance))
    selected=order[variance[order]>0][:5000]
    check('training-only selected genes',np.array_equal(genes[selected],data.genes))
    transformed=((raw['X'].astype(np.float64)[:,selected]-means[selected])/np.sqrt(variance[selected])).astype(np.float32)
    check('training-only scaling',np.allclose(transformed,data.expression.numpy(),atol=2e-5,rtol=2e-5),float(np.max(abs(transformed-data.expression.numpy()))))
    external=data.rows('external')
    check('external cells separated into five groups',set(external.evaluation_group)==set(GROUPS.values()))
    check('external unique pairs',not external.duplicated(['cell_id','drug_id']).any())
    check('external drugs seen in training',set(external.drug_id)<=set(splits['train'].drug_id))
    for s,f in [*splits.items(),('external',external)]:
        error=np.max(abs(f.response-np.log(f.IC50_curvecurator*1e6)))
        check('IC50 units: '+s,error<1e-9,float(error))
        data.indices(f)
    check('external heldout cells excluded from development',not set(external.loc[external.evaluation_group.eq('heldout_shared_cells'),'cell_id'])&set(pd.concat([splits['train'],splits['validation']]).cell_id))
    models={m:load_model(m,ROOT/'checkpoints'/m/('best.npz' if m=='model1' else 'best.pt'),data) for m in METHODS[:3]}
    expected_labels={**{f'gdsc2_{k}':v for k,v in [('training',splits['train']),('validation',splits['validation']),('test',splits['test'])]},
        **{name:external.loc[external.evaluation_group.eq(group)] for name,group in GROUPS.items()}}
    primary=['gdsc2_test','ctrp_heldout','ctrp_natural']
    for context,expected in expected_labels.items():
        frame=pd.read_csv(ROOT/f'results/core/{context}/predictions.csv')
        frames[context]=frame
        joined=frame.merge(expected[['cell_id','drug_id','response']],on=['cell_id','drug_id'],suffixes=('','_expected'),validate='one_to_one')
        check('response identity: '+context,len(joined)==len(frame)==len(expected) and np.allclose(joined.response,joined.response_expected,atol=1e-12))
        means=splits['train'].groupby('drug_id').response.mean()
        check('training-only drug mean: '+context,np.allclose(frame.drug_mean,frame.drug_id.map(means),atol=1e-12))
        query=expected if reinfer_all else expected.sample(min(64,len(expected)),random_state=718)
        keyed=frame.set_index(['cell_id','drug_id'])
        for m in METHODS[:3]:
            p=predict(models[m],m,data,query.drop(columns='response'))
            saved=keyed.loc[list(zip(query.cell_id,query.drug_id)),m].to_numpy()
            check(f'checkpoint reinference: {context}/{m}',np.allclose(p,saved,atol=3e-6,rtol=0),float(np.max(abs(p-saved))) if len(p) else 0)
        if context in primary:
            table=pd.read_csv(ROOT/f'results/core/{context}/per_drug_metrics.csv')
            for _,row in table.iterrows():
                g=frame.loc[frame.drug_id.eq(row.drug_id)]
                for m in METHODS:
                    score=regression_metrics(g.response,g[m])
                    for metric in ['rmse','spearman']:
                        value=score[metric];saved=row[f'{m}_{metric}']
                        check(f'per-drug {context}/{row.drug_id}/{m}/{metric}',(value is None and pd.isna(saved)) or (value is not None and np.isclose(value,saved,atol=1e-12)))
            summary=pd.read_csv(ROOT/'results/core/metrics_summary.csv')
            summary=summary.loc[summary.context.eq(context)&summary.aggregation.eq('per_drug_macro')]
            for m in METHODS:
                r=summary.loc[summary.method.eq(m)].iloc[0]
                check(f'macro RMSE: {context}/{m}',np.isclose(r.rmse,table[f'{m}_rmse'].mean(),atol=1e-12))
                check(f'macro Spearman: {context}/{m}',(pd.isna(r.spearman) and table[f'{m}_spearman'].isna().all()) or np.isclose(r.spearman,table[f'{m}_spearman'].mean(),atol=1e-12))
    tests=pd.read_csv(ROOT/'results/core/joint_hypothesis_tests.csv')
    pvalues=[]
    for _,r in tests.iterrows():
        if r.context=='matched_transfer':
            per=pd.read_csv(ROOT/'results/core/matched_transfer/per_drug_metrics.csv')
        else:
            per=pd.read_csv(ROOT/f'results/core/{r.context}/per_drug_metrics.csv')
        p,n=paired_test(per[f'{r["first"]}_{r.metric}']-per[f'{r["second"]}_{r.metric}'])
        check(f'Wilcoxon: {r.context}/{r["first"]}/{r["second"]}/{r.metric}',(p is None and pd.isna(r.raw_p)) or np.isclose(p,r.raw_p,atol=1e-14))
        pvalues.append(p)
    check('44-test joint Holm correction',np.allclose(np.array(holm(pvalues,44),float),tests.holm_p,equal_nan=True,atol=1e-12))
    paired=pd.read_csv(ROOT/'results/core/matched_transfer/identical_pair_predictions.csv')
    for m in METHODS:
        check('identical matched predictions: '+m,np.allclose(paired[m+'_gdsc'],paired[m+'_ctrp'],atol=2e-6,rtol=0))
    check('matched cohort size',len(paired)==2850)
    # Check the weighted rank implementation against explicit resampled observations.
    from scipy.stats import spearmanr
    y=np.array([1.,2.,2.,4.]);p=np.array([3.,1.,1.,4.]);w=np.array([[1,2,0,1],[0,1,2,1]])
    actual=weighted_spearman(y,p,w)
    expected=[spearmanr(np.repeat(y,k),np.repeat(p,k)).statistic for k in w]
    check('weighted bootstrap ranks equal explicit repeats',np.allclose(actual,expected))
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    write_json(output,{'all_passed':all(c['passed'] for c in checks),'n_checks':len(checks),
        'reinfer_all':reinfer_all,'python_executable':__import__('sys').executable,'checks':checks,
        'note':'Verification and smoke tests do not constitute new formal model training.'})
    print(json.dumps({'all_passed':True,'n_checks':len(checks),'output':str(output)},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'verification/verification.json')
    parser.add_argument('--reinfer-all',action='store_true')
    args=parser.parse_args()
    verify(args.output,args.reinfer_all)
