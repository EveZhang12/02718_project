"""正式训练完成后的 GDSC2 独立评价：中文表格、逐药物指标和配对细胞自助法。

本模块不选择或更新模型。CTRPv2（独立药物筛选）留给后续外部评价。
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
    """无法计算的相关性不强行当作零；同时单独记录有效药物数。"""
    x=np.asarray(values,dtype=float)
    return float(x[np.isfinite(x)].mean()) if np.isfinite(x).any() else None


def weighted_ranks(values, weights):
    """精确重现按重复次数展开样本后的平均秩，支持并列值和零权重。"""
    order=np.argsort(values,kind="stable")
    sorted_values=np.asarray(values)[order]
    starts=np.r_[0,np.flatnonzero(sorted_values[1:]!=sorted_values[:-1])+1]
    group_counts=np.add.reduceat(weights[:,order],starts,axis=1)
    ranks=np.cumsum(group_counts,axis=1)-(group_counts-1)/2
    inverse=np.empty(len(values),dtype=int)
    inverse[order]=np.repeat(np.arange(len(starts)),np.diff(np.r_[starts,len(values)]))
    return ranks[:,inverse]


def weighted_spearman(y,p,weights):
    """各行是一种重采样，结果等同于显式展开后计算 Spearman（斯皮尔曼相关）。"""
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
    """整组抽取细胞；同一细胞涉及的所有药物及两个模型使用相同抽样次数。"""
    if replicates<1:
        raise ValueError("自助重采样次数必须为正数")
    cells=np.asarray(sorted(frame.cell_id.unique()))
    rng=np.random.default_rng(seed)
    # 多项分布计数等同于有放回抽取 len(cells) 次；避免实际复制整张响应表。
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
        records.append({"药物ID":drug,"测试细胞数":len(group),
                        "模型RMSE下限":interval(mr)[0],"模型RMSE上限":interval(mr)[1],
                        "模型Spearman下限":interval(sr)[0],"模型Spearman上限":interval(sr)[1],
                        "模型减对照RMSE下限":interval(mr-br)[0],"模型减对照RMSE上限":interval(mr-br)[1],
                        "相关性有效重采样次数":int(np.isfinite(sr).sum())})
    if not records:
        raise ValueError("报告面板为空，不能计算逐药物置信区间")
    mr,br,sr=map(np.asarray,[model_rmse,base_rmse,rho])
    # 固定面板；不能随重采样中的预测效果挑选药物。
    summary={"重采样次数":replicates,"随机种子":seed,"细胞数":len(cells),"固定面板药物数":len(panel_ids),
             "模型宏平均RMSE的95%区间":interval(np.mean(mr,axis=0)),
             "对照宏平均RMSE的95%区间":interval(np.mean(br,axis=0)),
             "模型减对照宏平均RMSE的95%区间":interval(np.mean(mr-br,axis=0)),
             "模型宏平均Spearman的95%区间":interval(np.nanmean(sr,axis=0)),
             "解释":"按细胞身份配对重采样的百分位区间；固定已训练模型，不包含不同训练种子的变化。"}
    return pd.DataFrame(records),summary


PER_DRUG_CN={"drug_id":"药物ID","n":"评价细胞数","rmse":"均方根误差_RMSE",
             "spearman":"斯皮尔曼相关_Spearman","spearman_undefined_reason":"相关性无法计算原因",
             "n_training_cells":"训练细胞数","count_floor_met":"达到样本量门槛"}
REASONS={"fewer_than_3_observations":"少于3个观察值","constant_target":"实验答案没有变化",
         "constant_prediction":"预测值没有变化"}


def evaluate(run_dir,data,replicates=1000):
    run_dir=Path(run_dir)
    training=json.loads((run_dir/"metrics.json").read_text(encoding="utf-8"))
    if training["smoke_test_only"] or training["train_config"]["train_limit"] is not None:
        raise ValueError("正式测试要求使用完整训练集，不能拿试跑模型代替")
    if training["train_config"]["validation_limit"] is not None:
        raise ValueError("正式模型选择必须使用完整冻结验证集")
    model=load_checkpoint(run_dir/"best.pt",data)
    checkpoint=torch.load(run_dir/"best.pt",map_location="cpu",weights_only=True)
    if checkpoint["epoch"]!=training["selected_epoch"]:
        raise ValueError("选中模型与训练记录不一致")
    output=run_dir/"evaluation"
    output.mkdir(exist_ok=False)
    train,val=data.development_rows()
    # 到这里模型已固定；此前的训练代码和测试均不读 test 响应标签。
    test=data.shared.rows("test")
    test_ids=set(data.shared.cells.loc[data.shared.cells.split.eq("test"),"cell_id"])
    if (set(test.cell_id)!=test_ids or test_ids&(set(train.cell_id)|set(val.cell_id))
            or not set(test.drug_id)<=set(train.drug_id) or test.duplicated(["cell_id","drug_id"]).any()):
        raise ValueError("测试划分与冻结约定不一致")
    counts=train.groupby("drug_id").cell_id.nunique().to_dict()
    means=train.groupby("drug_id").response.mean()
    coverage=pd.read_csv(data.shared.root/"per_drug_coverage.csv")
    panel_ids=set(coverage.loc[coverage.internal_count_panel,"drug_id"])
    tables={};per_drug={}; summaries=[]
    for name,rows in [("训练集",train),("验证集",val),("测试集",test)]:
        if name=="验证集":
            saved=pd.read_csv(run_dir/"validation_predictions.csv")
            if not saved.pair_id.equals(rows.pair_id):
                raise ValueError("验证预测与冻结记录的顺序不同")
            p=saved.prediction.to_numpy()
        else:
            p=predict(model,data,rows,batch_size=256).prediction.to_numpy()
        frame=rows[["pair_id","cell_id","drug_id","response"]].copy()
        frame["prediction"]=p
        frame["baseline"]=rows.drug_id.map(means).to_numpy()
        if not np.isfinite(frame[["response","prediction","baseline"]]).all().all():
            raise ValueError("评价记录包含非有限数值")
        tables[name]=frame
        frame.rename(columns={"pair_id":"样本ID","cell_id":"细胞系ID","drug_id":"药物ID",
                              "response":"实验log_IC50","prediction":"模型预测log_IC50",
                              "baseline":"训练药物均值对照log_IC50"}).to_csv(output/f"{name}预测.csv",index=False,encoding="utf-8-sig")
        md=per_drug_metrics(rows,p,counts)
        bd=per_drug_metrics(rows,frame.baseline.to_numpy(),counts)
        per_drug[name]=(md,bd)
        for label,table in [("Model2_模型2",md),("药物均值对照",bd)]:
            cn=table.copy()
            cn["spearman_undefined_reason"]=cn.spearman_undefined_reason.map(REASONS).fillna("")
            cn.rename(columns=PER_DRUG_CN).to_csv(output/f"{name}_{label}_逐药物指标.csv",index=False,encoding="utf-8-sig")
        for label,pred in [("Model 2 指纹神经网络",p),("训练集药物均值对照",frame.baseline)]:
            scores=regression_metrics(rows.response,pred)
            summaries.append({"数据集":name,"统计口径":"所有记录合并","模型":label,"记录数":len(rows),
                              "细胞系数":rows.cell_id.nunique(),"药物数":rows.drug_id.nunique(),
                              "RMSE":scores["rmse"],"Spearman":scores["spearman"]})
    model_drugs,base_drugs=per_drug["测试集"]
    joined=model_drugs.merge(base_drugs,on="drug_id",suffixes=("_model","_baseline"),validate="one_to_one")
    panel=joined.loc[joined.drug_id.isin(panel_ids)].copy()
    if len(panel)!=len(panel_ids):
        raise ValueError("实际评价药物与预登记面板不一致")
    panel["rmse_difference"]=panel.rmse_model-panel.rmse_baseline
    delta=panel.rmse_difference.to_numpy()
    signed=wilcoxon(delta,alternative="two-sided",zero_method="wilcox") if np.any(delta!=0) else None
    ci,bootstrap=paired_cell_bootstrap(tables["测试集"],panel_ids,replicates)
    paired=panel[["drug_id","n_model","rmse_model","rmse_baseline","rmse_difference","spearman_model"]].rename(
        columns={"drug_id":"药物ID","n_model":"测试细胞数","rmse_model":"模型RMSE",
                 "rmse_baseline":"药物均值对照RMSE","rmse_difference":"模型减对照RMSE",
                 "spearman_model":"模型Spearman"})
    paired=paired.merge(ci,on=["药物ID","测试细胞数"],validate="one_to_one")
    paired.to_csv(output/"固定面板_逐药物结果与置信区间.csv",index=False,encoding="utf-8-sig")
    for label,table in [("Model 2 指纹神经网络",model_drugs),("训练集药物均值对照",base_drugs)]:
        restricted=table.loc[table.drug_id.isin(panel_ids)]
        summaries.append({"数据集":"测试集","统计口径":"固定面板逐药物等权宏平均","模型":label,
                          "记录数":int(restricted.n.sum()),"细胞系数":test.cell_id.nunique(),"药物数":len(restricted),
                          "RMSE":finite_mean(restricted.rmse),"Spearman":finite_mean(restricted.spearman)})
    summary=pd.DataFrame(summaries)
    summary.rename(columns={"RMSE":"均方根误差_RMSE","Spearman":"斯皮尔曼相关_Spearman"}).to_csv(
        output/"指标汇总.csv",index=False,encoding="utf-8-sig")
    result={"选中模型轮数":training["selected_epoch"],"实际训练轮数":training["epochs_completed"],
            "解释器":__import__('sys').executable,"模型文件SHA256":digest(run_dir/"best.pt"),
            "评价代码SHA256":digest(__file__),"测试响应文件SHA256":digest(data.shared.root/"GDSC2_test.csv"),
            "没有外部标签参与":"未加载 CTRPv2 外部响应表；测试指标不用于更改模型。",
            "汇总":summary.where(pd.notna(summary),None).to_dict(orient="records"),
            "固定面板":{"药物数":len(panel),"模型宏平均RMSE":finite_mean(panel.rmse_model),
                        "药物均值对照宏平均RMSE":finite_mean(panel.rmse_baseline),
                        "模型减对照宏平均RMSE":float(delta.mean()),
                        "模型宏平均Spearman":finite_mean(panel.spearman_model),
                        "模型相关性可计算药物数":int(panel.spearman_model.notna().sum()),
                        "模型RMSE较低药物数":int((delta<0).sum()),"模型RMSE较高药物数":int((delta>0).sum())},
            "配对细胞自助法":bootstrap,
            "跨药物配对检验":{"方法":"双侧 Wilcoxon 配对符号秩检验","统计量":float(signed.statistic) if signed else 0.,
                              "原始p值":float(signed.pvalue) if signed else 1.,
                              "Holm校正p值":float(signed.pvalue) if signed else 1.,
                              "预设检验数":1,"解释":"本次只有一个预设比较，校正值等于原始值；项目未来多模型比较需联合校正。"},
            "术语解释":{"RMSE":"均方根误差，单位与 log IC50 相同，越小越好。",
                        "Spearman":"斯皮尔曼等级相关，比较同一款药对不同细胞的敏感性排序。",
                        "宏平均":"每款药先算指标，再对药物等权平均；不同于合并所有记录计算。",
                        "药物均值对照":"每款药只预测其训练集平均答案，不使用细胞表达。药物内预测相同，Spearman 无法定义。",
                        "置信区间":"按细胞重采样得到的百分位 95% 区间，不代表单个患者的临床预测区间。"}}
    # pandas 的浮点列可能保留 NaN；写 JSON 前统一转为 null，防止输出不规范 JSON。
    def clean(value):
        if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
        if isinstance(value,list):return [clean(v) for v in value]
        if isinstance(value,float) and not np.isfinite(value):return None
        return value
    result=clean(result)
    (output/"评价结果.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(result["固定面板"],ensure_ascii=False,indent=2),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,required=True,help="已完成完整训练的独立输出目录")
    parser.add_argument("--data-root",type=Path,default=Path(__file__).resolve().parents[1]/"data/shared_data_v1")
    parser.add_argument("--bootstrap",type=int,default=1000,help="按细胞重采样的次数")
    args=parser.parse_args()
    evaluate(args.run_dir,Model2Data(args.data_root),args.bootstrap)


if __name__=="__main__":
    main()
