"""Train only on GDSC2 train/validation; test and external labels are never opened."""
import argparse
from dataclasses import asdict
import json
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from .data import Dataset, ROOT, digest
from .models import (FingerprintConfig, GraphConfig, FingerprintExpressionMLP,
                     GraphExpressionModel, CenteredPairDesign, solve_ridge, RidgeModel)
from .statistics import regression_metrics


def seed_everything(seed, threads=4):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def initialize(method, seed=718):
    seed_everything(seed)
    reference = FingerprintExpressionMLP(FingerprintConfig())
    if method == 'model2':
        return reference
    model = GraphExpressionModel(GraphConfig())
    for name in ['expression_encoder','prediction_head']:
        getattr(model,name).load_state_dict(getattr(reference,name).state_dict())
    return model


def load_model(method, path, data):
    if method == 'model1':
        z = np.load(path, allow_pickle=False)
        return RidgeModel(z['coef'], float(z['intercept']), float(z['alpha']), int(z['expression_dim']))
    c = torch.load(path, map_location='cpu', weights_only=True)
    if c['feature_signature'] != data.feature_signature(method):
        raise ValueError('Checkpoint feature signature mismatch.')
    model = FingerprintExpressionMLP(FingerprintConfig(**c['model_config'])) if method == 'model2' else GraphExpressionModel(GraphConfig(**c['model_config']))
    model.load_state_dict(c['state_dict']); model.eval()
    return model


@torch.no_grad()
def predict(model, method, data, rows, batch_size=256, expression=None):
    ci, di = data.indices(rows)
    expression = data.expression if expression is None else expression
    if method == 'model1':
        return model.predict(expression.numpy(), data.fingerprints.numpy(), ci.numpy(), di.numpy())
    model.eval()
    drug_features = model.drug_encoder(data.pack_graphs(np.arange(len(data.drugs)))) if method == 'model3' else None
    output = []
    for start in range(0, len(rows), batch_size):
        c,d = ci[start:start+batch_size],di[start:start+batch_size]
        if method == 'model3':
            p = model.prediction_head(torch.cat([model.expression_encoder(expression[c]),drug_features[d]],-1)).squeeze(-1)
        else:
            p = model(expression[c], data.fingerprints[d])
        output.append(p.numpy())
    return np.concatenate(output) if output else np.empty(0)


def fit(method, output, smoke=False, variant='full', seed=718):
    output = Path(output)
    if output.exists():
        raise FileExistsError('Choose a new output directory; existing experiments are preserved.')
    data = Dataset()
    train,val = data.rows('train'),data.rows('validation')
    assert not set(train.cell_id)&set(val.cell_id)
    if smoke:
        train=train.sample(128,random_state=seed).reset_index(drop=True)
        val=val.sample(64,random_state=seed).reset_index(drop=True)
    output.mkdir(parents=True)
    seed_everything(seed)
    started=time.perf_counter()
    expression=data.expression.clone()
    assignments=[]
    if variant=='drug_only':
        expression.zero_()
    elif variant=='shuffled':
        # Permute whole profiles inside each development partition, never across splits.
        rng=np.random.default_rng(seed)
        for rows in [train,val]:
            idx=np.sort(rows.cell_index.unique())
            permuted=rng.permutation(idx)
            expression[idx]=data.expression[permuted]
            assignments.extend({'target_cell_index':int(a),'source_cell_index':int(b),
                                'partition':'train' if rows is train else 'validation'} for a,b in zip(idx,permuted))
        pd.DataFrame(assignments).to_csv(output/'expression_assignment.csv',index=False)
    ci,di=data.indices(train)
    vi,vd=data.indices(val)
    y=torch.tensor(train.response.to_numpy(np.float32))
    history=[]
    best=float('inf')
    if method=='model1':
        design=CenteredPairDesign(expression.numpy(),data.fingerprints.numpy(),ci.numpy(),di.numpy())
        for alpha in ([1000.] if smoke else [1.,10.,100.,1000.,10000.]):
            model,diagnostics=solve_ridge(design,train.response.to_numpy(float),alpha)
            p=predict(model,method,data,val,expression=expression)
            rmse=regression_metrics(val.response,p)['rmse']
            history.append({'alpha':alpha,'validation_rmse':rmse,'diagnostics':diagnostics})
            if rmse<best:
                best=rmse; selected=alpha
                np.savez_compressed(output/'best.npz',coef=model.coef,intercept=model.intercept,alpha=alpha,expression_dim=model.expression_dim)
    else:
        model=initialize(method,seed)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        loader=DataLoader(np.arange(len(train)),batch_size=128,shuffle=True,generator=torch.Generator().manual_seed(seed))
        stale=0
        for epoch in range(1,(2 if smoke else 100)+1):
            model.train(); total=0.
            for index in loader:
                optimizer.zero_grad(set_to_none=True)
                drug=data.pack_graphs(di[index].numpy()) if method=='model3' else data.fingerprints[di[index]]
                p=model(expression[ci[index]],drug)
                loss=torch.nn.functional.mse_loss(p,y[index])
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite training loss.')
                loss.backward();optimizer.step();total+=float(loss.detach())*len(index)
            p=predict(model,method,data,val,batch_size=128,expression=expression)
            rmse=regression_metrics(val.response,p)['rmse']
            history.append({'epoch':epoch,'train_mse':total/len(train),'validation_rmse':rmse})
            if rmse<best:
                best=rmse;selected=epoch;stale=0
                torch.save({'state_dict':model.state_dict(),'model_config':asdict(model.config),
                    'feature_signature':data.feature_signature(method),'epoch':epoch,
                    'variant':variant,'smoke_test_only':smoke},output/'best.pt')
            else:
                stale+=1
            print(f'{method}/{variant} epoch={epoch} validation_rmse={rmse:.6f}',flush=True)
            if stale>=15:
                break
    result={'method':method,'variant':variant,'seed':seed,'smoke_test_only':smoke,
        'training_rows':len(train),'validation_rows':len(val),'selected_alpha_or_epoch':selected,
        'validation_rmse':best,'history':history,'seconds':time.perf_counter()-started,
        'note':'New reproduction, separate from historical formal checkpoints. No test/external labels opened.'}
    (output/'metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    train[['pair_id','cell_id','drug_id']].to_csv(output/'train_sample_ids.csv',index=False)
    val[['pair_id','cell_id','drug_id']].to_csv(output/'validation_sample_ids.csv',index=False)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method',choices=['model1','model2','model3'],required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--variant',choices=['full','drug_only','shuffled'],default='full')
    parser.add_argument('--seed',type=int,default=718)
    args=parser.parse_args()
    fit(args.method,args.output,args.smoke,args.variant,args.seed)
