"""模型固定后的独立评价与模型二横向比较；不更新参数、不调参。"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import torch

from model2.evaluate import paired_cell_bootstrap, weighted_spearman, interval, finite_mean
from model2.metrics import regression_metrics, per_drug_metrics
from model2.train import digest
from .data import Model3Data
from .train import load_checkpoint, predict

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"model3": "模型三：分子图神经网络", "model2": "模型二：指纹神经网络", "baseline": "训练集药物均值对照"}
CN_COLUMNS = {"pair_id": "样本ID", "cell_id": "细胞系ID", "drug_id": "药物ID", "response": "实验log_IC50",
              "model3": "模型三预测log_IC50", "model2": "模型二预测log_IC50", "baseline": "训练药物均值对照log_IC50"}


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    return value


def holm_correction(values, family_size):
    """未定义检验不输出伪 p 值；保守地保留预设检验家族大小。"""
    valid = [(i, float(p)) for i, p in enumerate(values) if p is not None]
    if len(valid) > family_size:
        raise ValueError("有效检验数超过预设家族大小。")
    adjusted, previous = [None] * len(values), 0.
    for rank, (i, p) in enumerate(sorted(valid, key=lambda item: item[1])):
        previous = max(previous, min(1., (family_size-rank)*p))
        adjusted[i] = previous
    return adjusted


def align_reference(rows, reference):
    """按稳定 ID 联结，不按 CSV 行号猜测对应关系；标签也必须一致。"""
    reference = reference.rename(columns={"样本ID": "pair_id", "细胞系ID": "cell_id", "药物ID": "drug_id",
        "实验log_IC50": "reference_y", "模型预测log_IC50": "reference_prediction"})
    joined = rows[["pair_id", "cell_id", "drug_id", "response"]].merge(
        reference[["pair_id", "cell_id", "drug_id", "reference_y", "reference_prediction"]],
        on=["pair_id", "cell_id", "drug_id"], how="left", validate="one_to_one", sort=False)
    if len(reference) != len(rows) or not joined.pair_id.equals(rows.pair_id.reset_index(drop=True)) or not np.allclose(
        joined.response, joined.reference_y, atol=1e-12, rtol=0):
        raise ValueError("模型二保存记录的身份、数量或答案与当前冻结数据不同。")
    if not np.isfinite(joined.reference_prediction).all():
        raise ValueError("参考模型存在缺失或非有限预测。")
    return joined.reference_prediction.to_numpy()


def paired_contrast(frame, panel_ids, first, second, replicates=1000, seed=1718):
    renamed = frame[["cell_id", "drug_id", "response", first, second]].rename(
        columns={first: "prediction", second: "baseline"})
    per_drug, summary = paired_cell_bootstrap(renamed, panel_ids, replicates, seed)
    summary["第一方法"], summary["第二方法"] = LABELS[first], LABELS[second]
    summary["差值方向"] = "第一方法减第二方法；RMSE（均方根误差）负值更好，Spearman（斯皮尔曼相关）正值更好。"
    if second == "baseline":
        summary["相关性差值95%区间"] = [None, None]
        summary["相关性说明"] = "药物均值对照在每药内部是常数，相关性差值无法定义。"
        return per_drug, summary
    cells = np.asarray(sorted(frame.cell_id.unique()))
    mapping = {cell: i for i, cell in enumerate(cells)}
    counts = np.random.default_rng(seed).multinomial(len(cells), np.full(len(cells), 1/len(cells)), size=replicates)
    differences = []
    for drug in sorted(panel_ids):
        group = frame.loc[frame.drug_id.eq(drug)]
        weights = counts[:, [mapping[cell] for cell in group.cell_id]]
        ra = weighted_spearman(group.response.to_numpy(), group[first].to_numpy(), weights)
        rb = weighted_spearman(group.response.to_numpy(), group[second].to_numpy(), weights)
        differences.append(ra-rb)
        chosen = per_drug["药物ID"].eq(drug)
        bounds = interval(ra-rb)
        per_drug.loc[chosen, "相关性差值下限"] = bounds[0]
        per_drug.loc[chosen, "相关性差值上限"] = bounds[1]
    array = np.asarray(differences)
    valid_counts = np.isfinite(array).sum(0)
    means = np.divide(np.nansum(array, axis=0), valid_counts,
                      out=np.full(replicates, np.nan), where=valid_counts > 0)
    summary["相关性差值95%区间"] = interval(means)
    summary["相关性说明"] = "每次在两模型都可定义相关性的药物上计算配对差值；不把未定义值填成零。"
    summary["相关性有效重采样次数"] = int(np.isfinite(means).sum())
    return per_drug, summary


def evaluate(run_dir, reference_dir, data, replicates=1000):
    run_dir, reference_dir = Path(run_dir), Path(reference_dir)
    training = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    reference = json.loads((reference_dir / "metrics.json").read_text(encoding="utf-8"))
    for item in [training, reference]:
        if item["smoke_test_only"] or item["train_config"]["train_limit"] is not None or item["train_config"]["validation_limit"] is not None:
            raise ValueError("横向正式评价不能使用小样本模型。")
    if training["train_config"] != reference["train_config"]:
        raise ValueError("两模型训练预算或学习规则不同。")
    if training["data_manifest_sha256"] != reference["data_manifest_sha256"] or training["data_manifest_sha256"] != digest(data.shared.root / "manifest.json"):
        raise ValueError("两模型数据版本不同。")
    for name in ["expression_dim", "encoder_hidden", "embedding_dim", "head_hidden", "dropout"]:
        if training["model_config"][name] != reference["model_config"][name]:
            raise ValueError(f"共享模块配置不同：{name}")
    for name in ["model.py", "data.py", "train.py", "metrics.py", "evaluate.py"]:
        if digest(ROOT / "model2" / name) != reference["source_sha256"][name]:
            raise ValueError("复用的模型二代码与其正式训练记录不一致。")
    expected_reference = json.loads((reference_dir / "evaluation/评价结果.json").read_text(encoding="utf-8"))
    if digest(reference_dir / "best.pt") != expected_reference["模型文件SHA256"]:
        raise ValueError("模型二权重与原评价不一致。")
    for name, expected in training["source_sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"模型三训练后源代码发生变化：{name}")
    for split in ["train", "validation"]:
        a = pd.read_csv(run_dir / f"{split}_sample_ids.csv")
        b = pd.read_csv(reference_dir / f"{split}_sample_ids.csv")
        if not a.equals(b):
            raise ValueError("两个模型的实际训练或验证记录不同。")
    model = load_checkpoint(run_dir / "best.pt", data)
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint["epoch"] != training["selected_epoch"]:
        raise ValueError("模型三权重与选中轮数不一致。")
    output = run_dir / "evaluation"
    output.mkdir(exist_ok=False)
    train, val = data.development_rows()
    # 模型和方案均固定后才打开保留测试标签；不加载外部响应表。
    test = data.shared.rows("test")
    test_ids = set(data.shared.cells.loc[data.shared.cells.split.eq("test"), "cell_id"])
    if (set(test.cell_id) != test_ids or test_ids & (set(train.cell_id) | set(val.cell_id))
            or not set(test.drug_id) <= set(train.drug_id) or test.duplicated(["cell_id", "drug_id"]).any()):
        raise ValueError("测试划分不符合冻结约定。")
    means = train.groupby("drug_id").response.mean()
    counts = train.groupby("drug_id").cell_id.nunique().to_dict()
    coverage = pd.read_csv(data.shared.root / "per_drug_coverage.csv")
    panel_ids = set(coverage.loc[coverage.internal_count_panel, "drug_id"])
    tables, drug_tables, summaries = {}, {}, []
    reference_hashes = {}
    for split, rows in [("训练集", train), ("验证集", val), ("测试集", test)]:
        source = reference_dir / "evaluation" / f"{split}预测.csv"
        p2 = align_reference(rows, pd.read_csv(source))
        reference_hashes[source.relative_to(ROOT).as_posix()] = digest(source)
        p3 = predict(model, data, rows, training["train_config"]["batch_size"]).prediction.to_numpy()
        frame = rows[["pair_id", "cell_id", "drug_id", "response"]].copy()
        frame["model3"], frame["model2"], frame["baseline"] = p3, p2, rows.drug_id.map(means).to_numpy()
        tables[split] = frame
        frame.rename(columns=CN_COLUMNS).to_csv(output / f"{split}三方法预测.csv", index=False, encoding="utf-8-sig")
        drug_tables[split] = {}
        for key, label in LABELS.items():
            scores = regression_metrics(rows.response, frame[key])
            drug_tables[split][key] = per_drug_metrics(rows, frame[key].to_numpy(), counts)
            summaries.append({"数据集": split, "统计口径": "所有记录合并", "模型": label,
                              "记录数": len(rows), "细胞系数": rows.cell_id.nunique(), "药物数": rows.drug_id.nunique(),
                              "均方根误差_RMSE": scores["rmse"], "斯皮尔曼相关_Spearman": scores["spearman"]})
    panel = None
    for key, label in LABELS.items():
        table = drug_tables["测试集"][key]
        selected = table.loc[table.drug_id.isin(panel_ids)].sort_values("drug_id")
        if len(selected) != len(panel_ids):
            raise ValueError("评价面板缺失预先指定的药物。")
        renamed = selected[["drug_id", "n", "rmse", "spearman"]].rename(columns={"drug_id": "药物ID",
            "n": "测试细胞数", "rmse": f"{key}_RMSE", "spearman": f"{key}_Spearman"})
        panel = renamed if panel is None else panel.merge(renamed, on=["药物ID", "测试细胞数"], validate="one_to_one")
        summaries.append({"数据集": "测试集", "统计口径": "固定面板逐药物等权宏平均", "模型": label,
                          "记录数": int(selected.n.sum()), "细胞系数": test.cell_id.nunique(), "药物数": len(selected),
                          "均方根误差_RMSE": finite_mean(selected.rmse), "斯皮尔曼相关_Spearman": finite_mean(selected.spearman)})
    comparisons, tests = [], []
    for first, second in itertools.combinations(LABELS, 2):
        ci, summary = paired_contrast(tables["测试集"], panel_ids, first, second, replicates)
        summary["宏平均RMSE差值"] = float((panel[f"{first}_RMSE"]-panel[f"{second}_RMSE"]).mean())
        summary["宏平均Spearman配对差值"] = finite_mean(panel[f"{first}_Spearman"]-panel[f"{second}_Spearman"])
        ci.to_csv(output / f"{first}_对_{second}_逐药物置信区间.csv", index=False, encoding="utf-8-sig")
        comparisons.append(summary)
        for metric in ["RMSE", "Spearman"]:
            delta = (panel[f"{first}_{metric}"]-panel[f"{second}_{metric}"]).dropna().to_numpy()
            test_result = wilcoxon(delta, alternative="two-sided", zero_method="wilcox") if len(delta) and np.any(delta != 0) else None
            p = float(test_result.pvalue) if test_result else (1. if len(delta) else None)
            tests.append({"第一方法": LABELS[first], "第二方法": LABELS[second], "指标": metric,
                          "有效药物数": len(delta), "原始p值": p,
                          "解释": "双侧 Wilcoxon（配对符号秩检验）" if len(delta) else "常数对照的药物内相关性无法定义，不能检验。"})
    adjusted = holm_correction([row["原始p值"] for row in tests], family_size=6)
    for row, p in zip(tests, adjusted):
        row["Holm校正p值"] = p
    cn_panel = panel.rename(columns={f"{key}_{metric}": f"{LABELS[key]}_{metric}" for key in LABELS for metric in ["RMSE", "Spearman"]})
    cn_panel.to_csv(output / "固定面板_三方法逐药物指标.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summaries).to_csv(output / "三方法指标汇总.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(tests).to_csv(output / "跨药物配对检验.csv", index=False, encoding="utf-8-sig")
    result = clean({"模型": "模型三 GINE（含边特征的图同构网络）", "实际训练轮数": training["epochs_completed"],
        "选中模型轮数": training["selected_epoch"], "模型文件SHA256": digest(run_dir / "best.pt"),
        "评价代码SHA256": digest(__file__), "测试响应SHA256": digest(data.shared.root / "GDSC2_test.csv"),
        "模型二参考预测SHA256": reference_hashes, "汇总": summaries, "配对比较": comparisons, "跨药物检验": tests,
        "检验家族说明": "预设六项方法-指标比较；四项有效，两个涉及常数对照相关性的检验未定义；Holm（多重检验校正）保守保留家族大小六。后续加入模型一或外部结果应重新定义联合检验家族。",
        "公平性核对": {"同一数据清单": True, "实际训练验证样本完全相同": True, "训练配置完全相同": True,
            "共享表达与预测模块代码相同": True, "测试固定面板药物数": len(panel_ids),
            "模型二参数数": reference["parameters"], "模型三参数数": training["parameters"],
            "每模型配置数": 1, "外部标签参与": False},
        "解释边界": "单个种子、一次冻结划分，且模型二测试结果此前已经公开；不是联合盲测。架构参数量与运行时间不相等；相关药物间的统计检验应谨慎解释。尚无临床或跨实验筛选泛化结论。"})
    (output / "横向评价结果.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"测试集模型三": summaries[6], "固定面板模型三": summaries[9],
                      "模型三减模型二": comparisons[0]}, ensure_ascii=False, indent=2), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "runs/model2_full_20261108")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/shared_data_v1")
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    torch.set_num_threads(4)
    evaluate(args.run_dir, args.reference_dir, Model3Data(args.data_root), args.bootstrap)
