"""从已完成的正式实验导出轻量结果包；不训练、不改写原始实验文件。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".project_structure_watch/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False,
                     "svg.fonttype": "path", "font.size": 10})
COLORS = ["#227C9D", "#D58A3A"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_figure(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(output / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def draw_figures(output, training, evaluation, panel):
    history = training["history"]
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    axes[0].plot(epochs, [row["train_mse"] for row in history],
                 label="训练批次均方误差（含随机屏蔽）", color=COLORS[0])
    axes[0].plot(epochs, [row["validation"]["rmse"] ** 2 for row in history],
                 label="验证均方误差（关闭随机屏蔽）", color=COLORS[1])
    axes[0].set(title="训练与验证曲线", xlabel="训练轮数", ylabel="均方误差 MSE")
    axes[0].legend(fontsize=8)
    axes[1].plot(epochs, [row["validation"]["rmse"] for row in history], color=COLORS[0])
    axes[1].axvline(training["selected_epoch"], color=COLORS[1], linestyle="--",
                    label=f"保留第 {training['selected_epoch']} 轮模型")
    axes[1].set(title=f"实际训练 {training['epochs_completed']} 轮，按验证误差选模型",
                xlabel="训练轮数", ylabel="验证均方根误差 RMSE（越低越好）")
    axes[1].legend(fontsize=9)
    for ax in axes:
        ax.grid(alpha=.2)
    save_figure(fig, output, "图1_训练过程")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    axes[0].scatter(panel["药物均值对照RMSE"], panel["模型RMSE"],
                    color=COLORS[0], s=22, alpha=.7)
    bound = panel[["药物均值对照RMSE", "模型RMSE"]].max().max() * 1.05
    axes[0].plot([0, bound], [0, bound], "--", color="gray", label="两种方法误差相同")
    axes[0].set(xlabel="药物均值对照的均方根误差 RMSE",
                ylabel="模型二的均方根误差 RMSE", title="每点一款药；虚线下方表示模型误差更小")
    axes[0].legend(fontsize=8)
    axes[1].hist(panel["模型Spearman"].dropna(), bins=18, color=COLORS[0], edgecolor="white")
    axes[1].set(xlabel="模型逐药物斯皮尔曼等级相关 Spearman", ylabel="药物数量",
                title=f"固定面板：{len(panel)} 款药的细胞敏感性排序")
    for ax in axes:
        ax.grid(alpha=.15)
    save_figure(fig, output, "图2_逐药物测试结果")

    rows = evaluation["汇总"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.9), layout="constrained")
    x = np.arange(3)
    for index, (label, color) in enumerate(zip(["模型二", "药物均值对照"], COLORS)):
        selected = [rows[2 * split + index] for split in range(3)]
        for ax, metric in zip(axes[:2], ["RMSE", "Spearman"]):
            bars = ax.bar(x + (index - .5) * .36, [r[metric] for r in selected],
                          width=.36, label=label, color=color)
            ax.bar_label(bars, fmt="%.4f", fontsize=8, padding=3)
    for ax in axes[:2]:
        ax.set_xticks(x, ["训练集", "验证集", "测试集"])
        ax.grid(axis="y", alpha=.2)
        ax.legend(fontsize=8, loc="lower left")
    axes[0].set(title="所有记录合并：预测误差", ylabel="均方根误差 RMSE（越低越好）", ylim=(0, 1.48))
    axes[1].set(title="所有记录合并：排序相关", ylabel="斯皮尔曼相关 Spearman（越高越好）", ylim=(0, 1.05))
    boot = evaluation["配对细胞自助法"]
    values = [rows[6]["RMSE"], rows[7]["RMSE"]]
    intervals = [boot["模型宏平均RMSE的95%区间"], boot["对照宏平均RMSE的95%区间"]]
    errors = np.array([[v - ci[0] for v, ci in zip(values, intervals)],
                       [ci[1] - v for v, ci in zip(values, intervals)]])
    bars = axes[2].bar([0, 1], values, color=COLORS, yerr=errors, capsize=5)
    for i, value in enumerate(values):
        axes[2].text(i, intervals[i][1] + .025, f"{value:.4f}", ha="center", fontsize=9)
    axes[2].set_xticks([0, 1], ["模型二", "药物均值对照"])
    axes[2].set(title=f"测试集：{len(panel)} 款药等权平均", ylabel="逐药物宏平均 RMSE（越低越好）", ylim=(0, 1.48))
    axes[2].grid(axis="y", alpha=.2)
    fig.supxlabel("右图误差线：配对细胞重采样的 95% 置信区间；两种统计口径不可混用。", fontsize=10)
    save_figure(fig, output, "图3_关键指标对比")


def export(run, output):
    archive = output.parent / f"{output.name}_上传包.zip"
    if output.exists() or archive.exists():
        raise FileExistsError("目标目录或压缩包已存在；请使用新的输出路径，保护已有结果。")
    training = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    evaluation = json.loads((run / "evaluation/评价结果.json").read_text(encoding="utf-8"))
    panel = pd.read_csv(run / "evaluation/固定面板_逐药物结果与置信区间.csv")
    if training["smoke_test_only"]:
        raise ValueError("仅接受正式训练结果，不能把小样本试跑当作正式结果。")
    assert len(training["history"]) == training["epochs_completed"] == evaluation["实际训练轮数"]
    assert training["selected_epoch"] == evaluation["选中模型轮数"]
    assert len(panel) == evaluation["固定面板"]["药物数"]
    assert np.isclose(panel["模型RMSE"].mean(), evaluation["固定面板"]["模型宏平均RMSE"])
    assert np.isclose(panel["模型Spearman"].mean(), evaluation["固定面板"]["模型宏平均Spearman"])
    output.mkdir(parents=True)
    copied = {
        "指标汇总.csv": run / "evaluation/指标汇总.csv",
        "逐药物结果与置信区间.csv": run / "evaluation/固定面板_逐药物结果与置信区间.csv",
    }
    for name, source in copied.items():
        shutil.copy2(source, output / name)
        assert digest(output / name) == digest(source)
    pd.DataFrame([{
        "轮数": r["epoch"], "训练批次均方误差_MSE": r["train_mse"],
        "验证均方根误差_RMSE": r["validation"]["rmse"],
        "验证斯皮尔曼相关_Spearman": r["validation"]["spearman"],
    } for r in training["history"]]).to_csv(output / "训练历史.csv", index=False, encoding="utf-8-sig")
    summary = {k: v for k, v in evaluation.items() if k != "解释器"}
    summary.update({
        "模型定义": "Model 2（模型二）：分子指纹多层感知机 MLP + 基因表达编码器；对应项目方案第二个模型。",
        "网络结构": {"表达分支": [5000, 256, 128], "指纹分支": [2048, 256, 128],
                     "拼接后预测分支": [256, 128, 1], "可学习参数数": training["parameters"],
                     "激活函数": "ReLU（修正线性激活）", "随机屏蔽比例": training["model_config"]["dropout"]},
        "预测标签": "ln(IC50 / 1 µM)：以 1 微摩尔为参照的自然对数半数抑制浓度，越低表示越敏感。",
        "训练设置": {"随机种子": training["train_config"]["seed"], "每批记录数": training["train_config"]["batch_size"],
                     "学习率": training["train_config"]["learning_rate"], "权重衰减": training["train_config"]["weight_decay"],
                     "轮数上限": training["train_config"]["epochs"], "早停耐心轮数": training["train_config"]["patience"],
                     "损失函数": "MSE（均方误差）", "优化器": "AdamW（带权重衰减的自适应优化器）",
                     "参数更新次数": training["optimizer_updates"], "训练验证耗时秒": training["elapsed_seconds"],
                     "计算设备": "CPU（中央处理器）", "依赖版本": training["environment"]},
        "评价设计": "按细胞系隔离训练、验证、测试；仅按验证集选择模型；固定面板至少 50 个训练细胞和 30 个测试细胞；未做留药物或外部筛选评价。",
        "数据文件": {"目录": "data/shared_data_v1", "训练": "GDSC2_train.csv", "验证": "GDSC2_validation.csv",
                     "测试": "GDSC2_test.csv", "表达特征": "expression_features.npz", "药物指纹": "drug_fingerprints.npz",
                     "身份映射": ["cells.csv", "drugs.csv"], "预处理校验": "expression_preprocessor.npz",
                     "冻结清单": "manifest.json", "固定面板": "per_drug_coverage.csv"},
        "解释边界": "单次划分和单个训练种子；不证明临床效果，也不能单独证明表达特征贡献。未完成项目方案中的三模型比较和 CTRPv2（独立药物筛选数据）外部评价。",
        "源文件SHA256摘要": {str(p.relative_to(ROOT)).replace("\\", "/"): digest(p)
                           for p in [run / "metrics.json", run / "evaluation/评价结果.json", *copied.values()]},
    })
    (output / "实验摘要.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    draw_figures(output, training, evaluation, panel)
    p = evaluation["固定面板"]
    interval = evaluation["配对细胞自助法"]["模型减对照宏平均RMSE的95%区间"]
    document = f"""# 模型二：GDSC2 正式训练关键结果

本目录可单独上传到共同仓库的 `results/model2_gdsc2/`，无需上传完整报告。全部内容来自已保存的正式实验；导出时没有重新训练。

**模型做什么：**输入细胞的 5,000 个基因表达值和药物的 2,048 位分子指纹，预测 `ln(IC50 / 1 µM)`（自然对数半数抑制浓度，越低越敏感）。采用项目方案的 Model 2（模型二）：指纹 MLP（多层感知机）加表达编码器。

**训练多少：**使用全部 {training['training_rows']:,} 条训练记录、{training['training_cells']} 个细胞系、{training['training_drugs']} 款药，实际训练 **{training['epochs_completed']} 轮**，保留验证误差最低的**第 {training['selected_epoch']} 轮**。验证集 6,183 条，测试集 10,168 条；三者细胞系互不重叠。测试集仅用于模型固定后的评价。

| 测试集评价口径 | 模型二 | 药物均值对照 |
|---|---:|---:|
| 总体 RMSE（均方根误差） | {evaluation['汇总'][4]['RMSE']:.4f} | {evaluation['汇总'][5]['RMSE']:.4f} |
| 总体 Spearman（斯皮尔曼等级相关） | {evaluation['汇总'][4]['Spearman']:.4f} | {evaluation['汇总'][5]['Spearman']:.4f} |
| 逐药物宏平均 RMSE（固定 {len(panel)} 款药） | {p['模型宏平均RMSE']:.4f} | {p['药物均值对照宏平均RMSE']:.4f} |
| 逐药物宏平均 Spearman | {p['模型宏平均Spearman']:.4f} | 无法定义 |

RMSE 越小越好；Spearman 越接近 1，预测与真实排序越一致，**不是准确率**。总体把记录混在一起算；宏平均先逐药物计算，再让每款药等权平均。对照只预测该药在训练集的平均答案，同一药对所有细胞预测相同，因此药物内没有可比较的预测排序；CSV 中该相关性留空。

固定面板中 **{p['模型RMSE较低药物数']}/{len(panel)} 款药**的模型误差更低。模型减对照的宏平均 RMSE 为 {p['模型减对照宏平均RMSE']:.4f}，配对细胞重采样 95% 置信区间为 [{interval[0]:.4f}, {interval[1]:.4f}]（负值表示模型误差更低）。这是单次划分结果；区间未包含重新训练的随机波动。尚未证明临床效果或表达特征的独立贡献，也未完成其他模型比较及外部数据评价。

| 文件 | 用途 |
|---|---|
| `图1_训练过程.png / .svg` | 看训练误差和验证误差如何变化、为什么保留第 {training['selected_epoch']} 轮；训练曲线含随机屏蔽，与关闭屏蔽的验证曲线计算方式不同 |
| `图2_逐药物测试结果.png / .svg` | 看每款药相对对照是否改善，以及细胞敏感性排序的分布 |
| `图3_关键指标对比.png / .svg` | 汇报用总览；右图为逐药物宏平均及其 95% 置信区间 |
| `指标汇总.csv` | 训练、验证、测试及固定面板的精确指标；可用 Excel 打开 |
| `逐药物结果与置信区间.csv` | {len(panel)} 款药各自的误差、相关性和区间；药物 ID 可对应共享数据的 `drugs.csv` |
| `训练历史.csv` | 每一轮的训练和验证指标，可重新绘图 |
| `实验摘要.json` | 架构、训练设置、用到的数据文件名、精确结果及来源校验摘要；不含本机绝对路径 |

PNG（位图）适合直接查看或放幻灯片；SVG（矢量图）适合放大排版。CSV 为带中文表头的 UTF-8 编码表格。该目录仅含结果，不含原始数据、模型权重或完整报告；复现实验还需项目代码、训练配置与共享数据。

![训练过程](图1_训练过程.png)
![逐药物结果](图2_逐药物测试结果.png)
![关键指标对比](图3_关键指标对比.png)
"""
    (output / "README.md").write_text(document, encoding="utf-8")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(output.iterdir()):
            bundle.write(path, arcname=f"{output.name}/{path.name}")
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        assert len(bundle.namelist()) == len(list(output.iterdir()))
    print(f"已导出 {len(list(output.iterdir()))} 个文件：{output.relative_to(ROOT)}")
    print(f"压缩包：{archive.relative_to(ROOT)}（{archive.stat().st_size / 1024:.1f} KB）")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/model2_full_20261108", help="已完成的正式实验目录")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/model2_gdsc2", help="新的独立结果目录")
    args = parser.parse_args()
    export(args.run_dir.resolve(), args.output_dir.resolve())
