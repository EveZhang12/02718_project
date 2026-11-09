"""Model 2 训练：支持小样本试跑及完整训练，训练期间只读取训练和验证标签。

python -m model2.train --smoke --output-dir runs/model2_smoke
python -m model2.train --train --epochs 20 --output-dir runs/model2_development
本入口不使用测试集或外部标签；测试评价由 model2.evaluate 独立完成。
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import Model2Data
from .metrics import per_drug_metrics, regression_metrics
from .model import FingerprintExpressionMLP, ModelConfig


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 718
    epochs: int = 2
    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    train_limit: int | None = 128
    validation_limit: int | None = 64
    threads: int = 1
    patience: int | None = None
    min_delta: float = 0.0

    def __post_init__(self):
        if min(self.epochs, self.batch_size, self.threads) < 1 or self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("Invalid training hyperparameters")
        if any(n is not None and n < 1 for n in [self.train_limit, self.validation_limit]):
            raise ValueError("Sample limits must be positive")
        if (self.patience is not None and self.patience < 1) or self.min_delta < 0:
            raise ValueError("早停等待轮数应为正数，最小改善量不能为负")


def seed_everything(seed, threads=1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4*1024**2), b""):
            h.update(block)
    return h.hexdigest()


def feature_signature(data):
    root = data.shared.root
    return {name: digest(root/name) for name in ["cells.csv", "drugs.csv", "expression_features.npz",
                                               "expression_preprocessor.npz", "drug_fingerprints.npz"]}


@torch.no_grad()
def predict(model, data, rows, batch_size=256):
    """Predict from registered cell/drug IDs and indices, with no response column required.

    Returns pair IDs and predictions in the incoming row order. Unknown cells/drugs
    need an explicit upstream feature transform, which is outside this frozen adapter.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    model.eval()
    device = next(model.parameters()).device
    parts = []
    for start in range(0, len(rows), batch_size):
        batch = data.batch(rows.iloc[start:start+batch_size], device, include_target=False)
        p = model(batch["expression"], batch["fingerprints"]).cpu().numpy()
        if not np.isfinite(p).all():
            raise ValueError("Nonfinite prediction")
        parts.append(p)
    ids = rows.pair_id.to_numpy() if "pair_id" in rows else (rows.cell_id+"|"+rows.drug_id).to_numpy()
    return pd.DataFrame({"pair_id": ids, "prediction": np.concatenate(parts) if parts else np.empty(0)})


def load_checkpoint(path, data):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["feature_signature"] != feature_signature(data):
        raise ValueError("Checkpoint and dataset feature registries/preprocessor differ")
    model = FingerprintExpressionMLP(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def fit(data, output_dir, config=TrainConfig(), model_config=ModelConfig(), smoke=True):
    """完整使用冻结训练划分；按验证误差选择模型，保存可追溯的中文日志。"""
    if smoke and (config.train_limit is None or config.validation_limit is None
                  or config.train_limit > 512 or config.validation_limit > 256 or config.epochs > 3):
        raise ValueError("Smoke test must stay bounded: <=512 train, <=256 validation, <=3 epochs")
    if (model_config.expression_dim != data.shared.expression.shape[1]
            or model_config.fingerprint_dim != data.shared.fingerprints.shape[1]):
        raise ValueError("Model feature dimensions differ from the dataset")
    output_dir = Path(output_dir)
    # Never overwrite existing experiment outputs.
    output_dir.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    seed_everything(config.seed, config.threads)
    full_train, full_val = data.development_rows()

    def subset(rows, limit):
        return rows.sample(n=min(limit, len(rows)), random_state=config.seed).reset_index(drop=True) if limit else rows.reset_index(drop=True)

    train, val = subset(full_train, config.train_limit), subset(full_val, config.validation_limit)
    train_counts = train.groupby("drug_id").cell_id.nunique().to_dict()
    model = FingerprintExpressionMLP(model_config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    criterion = nn.MSELoss()
    generator = torch.Generator().manual_seed(config.seed)
    # 表达和指纹只缓存一次；每批根据细胞和药物行号取特征，避免 pandas 成为训练瓶颈。
    expression = torch.as_tensor(data.shared.expression,dtype=torch.float32)
    fingerprints = torch.as_tensor(data.shared.fingerprints.astype(np.float32))
    cell_indices, drug_indices, targets = data.indexed_tensors(train)
    indices = DataLoader(np.arange(len(train)), batch_size=config.batch_size, shuffle=True, generator=generator)
    history, best, gradient_checks = [], float("inf"), {}
    first_step_changed = {}
    signature = feature_signature(data)
    stale_epochs, updates = 0, 0
    log_path = output_dir/"训练日志.jsonl"
    header = {"随机种子":config.seed,"最多轮数":config.epochs,"批量大小":config.batch_size,
              "训练记录数":len(train),"验证记录数":len(val),"解释器":__import__('sys').executable,
              "设备":"CPU（中央处理器）","早停等待轮数":config.patience}
    (output_dir/"训练配置.json").write_text(json.dumps({"训练":asdict(config),"网络":model_config.to_dict(),
                    "中文摘要":header,"特征文件签名":signature},ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(header,ensure_ascii=False),flush=True)
    for epoch in range(1, config.epochs+1):
        epoch_start = time.perf_counter()
        model.train()
        squared_error, observations = 0.0, 0
        for index in indices:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(expression[cell_indices[index]],fingerprints[drug_indices[index]])
            loss = criterion(prediction,targets[index])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            if not gradient_checks:
                for name in ["expression_encoder", "drug_encoder", "prediction_head"]:
                    params = list(getattr(model,name).parameters())
                    valid = all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
                    norm = float(torch.sqrt(sum(p.grad.square().sum() for p in params)))
                    gradient_checks[name] = {"finite": bool(valid), "norm": norm}
                    if not valid or norm <= 0:
                        raise ValueError(f"Missing, zero or nonfinite gradient in {name}")
                before = {name: next(getattr(model,name).parameters()).detach().clone() for name in gradient_checks}
            optimizer.step()
            updates += 1
            if not first_step_changed:
                first_step_changed = {name: not torch.equal(value, next(getattr(model,name).parameters()).detach())
                                      for name,value in before.items()}
                if not all(first_step_changed.values()):
                    raise ValueError("Optimizer did not update every branch")
            squared_error += float(loss.detach()) * len(index)
            observations += len(index)
        validation_prediction = predict(model, data, val, config.batch_size).prediction.to_numpy()
        scores = regression_metrics(val.response, validation_prediction)
        history.append({"epoch": epoch, "train_mse": squared_error/observations, "validation": scores})
        improved = scores["rmse"] < best-config.min_delta
        if improved:
            best = scores["rmse"]
            stale_epochs = 0
            torch.save({"state_dict": model.state_dict(), "model_config": model_config.to_dict(),
                        "train_config": asdict(config), "feature_signature": signature,
                        "epoch": epoch, "smoke_test_only": smoke}, output_dir/"best.pt")
        else:
            stale_epochs += 1
        status = {"轮数":epoch,"训练均方误差":squared_error/observations,
                  "验证均方根误差":scores["rmse"],"验证总体斯皮尔曼相关":scores["spearman"],
                  "更新最佳模型":improved,"连续未改善轮数":stale_epochs,
                  "本轮秒数":round(time.perf_counter()-epoch_start,3)}
        with log_path.open("a",encoding="utf-8") as stream:
            stream.write(json.dumps(status,ensure_ascii=False,allow_nan=False)+"\n")
        print(f"第 {epoch}/{config.epochs} 轮 | 训练 MSE（均方误差）={status['训练均方误差']:.5f} | "
              f"验证 RMSE（均方根误差）={scores['rmse']:.5f} | 用时 {status['本轮秒数']:.1f} 秒"+
              (" | 已保存最佳模型" if improved else ""),flush=True)
        if config.patience is not None and stale_epochs >= config.patience:
            print(f"提前停止：验证误差连续 {config.patience} 轮未改善。",flush=True)
            break
    best_model = load_checkpoint(output_dir/"best.pt",data)
    predictions = predict(best_model, data, val.drop(columns="response"), config.batch_size)
    # Reload must reproduce the selected checkpoint's predictions exactly.
    restored = predict(load_checkpoint(output_dir/"best.pt",data), data, val, config.batch_size)
    checkpoint_roundtrip = np.array_equal(predictions.prediction, restored.prediction)
    if not checkpoint_roundtrip:
        raise ValueError("Checkpoint predictions did not roundtrip")
    per_drug = per_drug_metrics(val, predictions.prediction.to_numpy(),train_counts)
    predictions.assign(cell_id=val.cell_id.to_numpy(), drug_id=val.drug_id.to_numpy(),
                       response=val.response.to_numpy()).to_csv(output_dir/"validation_predictions.csv",index=False)
    per_drug.to_csv(output_dir/"validation_per_drug.csv",index=False)
    train[["pair_id","cell_id","drug_id"]].to_csv(output_dir/"train_sample_ids.csv",index=False)
    val[["pair_id","cell_id","drug_id"]].to_csv(output_dir/"validation_sample_ids.csv",index=False)
    selected_checkpoint = torch.load(output_dir/"best.pt",map_location="cpu",weights_only=True)
    result = {"smoke_test_only": smoke, "model_config":model_config.to_dict(), "train_config":asdict(config),
              "parameters": sum(p.numel() for p in model.parameters()),
              "training_rows":len(train), "training_cells":train.cell_id.nunique(), "training_drugs":train.drug_id.nunique(),
              "validation_rows":len(val), "validation_cells":val.cell_id.nunique(), "validation_drugs":val.drug_id.nunique(),
              "history":history, "selected_epoch":selected_checkpoint["epoch"],
              "selection_rule":"minimum validation pooled RMSE; test/external not evaluated",
              "validation_metrics":regression_metrics(val.response,predictions.prediction),
              "per_drug_spearman_defined":int(per_drug.spearman.notna().sum()),
              "first_step_gradients":gradient_checks, "first_step_parameters_changed":first_step_changed,
              "checkpoint_roundtrip":checkpoint_roundtrip,
              "epochs_completed":len(history),"optimizer_updates":updates,
              "stopped_early":len(history)<config.epochs,"elapsed_seconds":time.perf_counter()-started,
              "python_executable":__import__('sys').executable,
              "字段说明":{"epochs_completed":"实际完成轮数","selected_epoch":"验证误差最小的模型所在轮数",
                          "optimizer_updates":"参数更新次数","stopped_early":"是否在上限前触发早停",
                          "validation_metrics":"选中模型的验证集指标","rmse":"均方根误差，越小越好",
                          "spearman":"斯皮尔曼等级相关，越接近 1 排序越一致",
                          "train_mse":"训练各批次更新前的均方误差加权平均",
                          "model_config":"网络结构配置，详见预登记方案的字段解释",
                          "train_config":"训练配置，详见预登记方案的字段解释",
                          "elapsed_seconds":"训练和验证总耗时，单位秒",
                          "smoke_test_only":"是否仅小样本试跑；false 表示完整训练"},
              "source_sha256":{p.name:digest(p) for p in Path(__file__).parent.glob("*.py")},
              "data_manifest_sha256":digest(data.shared.root/"manifest.json"),
              "feature_signature":selected_checkpoint["feature_signature"],
              "environment":{"python":platform.python_version(), **{m:metadata.version(m) for m in ["numpy","pandas","scipy","torch"]}},
              "limitations":["sampled smoke metrics do not estimate model performance"] if smoke else []}
    (output_dir/"metrics.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke",action="store_true")
    mode.add_argument("--train",action="store_true")
    parser.add_argument("--data-root",type=Path,default=Path(__file__).resolve().parents[1]/"data/shared_data_v1")
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--epochs",type=int)
    parser.add_argument("--config",type=Path,help="中文说明的预登记实验方案 JSON")
    args = parser.parse_args()
    model_config = ModelConfig()
    if args.config:
        if args.smoke or args.epochs is not None:
            parser.error("完整方案不能与试跑或单独指定轮数同时使用")
        plan=json.loads(args.config.read_text(encoding="utf-8"))
        config=TrainConfig(**plan["训练"])
        model_config=ModelConfig(**plan["模型"])
    else:
        config = TrainConfig(epochs=args.epochs if args.epochs is not None else (2 if args.smoke else 20),
                             train_limit=128 if args.smoke else None, validation_limit=64 if args.smoke else None)
    result = fit(Model2Data(args.data_root),args.output_dir,config,model_config,smoke=args.smoke)
    if args.config:
        (args.output_dir/"预登记方案.json").write_text(args.config.read_text(encoding="utf-8"),encoding="utf-8")
    print(json.dumps({"仅为小样本试跑":result["smoke_test_only"],"训练记录数":result["training_rows"],
                      "验证记录数":result["validation_rows"],"实际轮数":result["epochs_completed"],
                      "最佳轮数":result["selected_epoch"],"验证均方根误差":result["validation_metrics"]["rmse"],
                      "保存重载预测一致":result["checkpoint_roundtrip"]},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
