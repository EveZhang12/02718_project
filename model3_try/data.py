"""读取同一冻结共享包，校验分子图，并构造彼此没有连边的图批次。"""
from dataclasses import dataclass, replace
import json

import numpy as np
import torch

from model2.data import Model2Data


@dataclass(frozen=True)
class GraphBatch:
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    node_graph: torch.Tensor
    row_graph: torch.Tensor
    graph_count: int

    def to(self, device):
        return replace(self, **{k: getattr(self, k).to(device) for k in
                               ["x", "edge_index", "edge_attr", "node_graph", "row_graph"]})


class Model3Data(Model2Data):
    def __init__(self, root=None):
        super().__init__(**({"root": root} if root is not None else {}))
        self.graphs = [self.shared.graph(i) for i in range(len(self.shared.drugs))]
        self.graph_validation = self.validate_graphs()
        self.graph_tensors = [tuple(torch.from_numpy(np.array(g[k], copy=True))
                                   for k in ["x", "edge_index", "edge_attr"]) for g in self.graphs]
        self.expression = torch.as_tensor(self.shared.expression, dtype=torch.float32)

    def validate_graphs(self):
        schema = json.loads((self.shared.root / "chemical_feature_schema.json").read_text(encoding="utf-8"))["graph"]
        z = self.shared._graphs
        atom_ptr, edge_ptr = z["atom_ptr"], z["edge_ptr"]
        checks = {}

        def check(name, condition):
            if not condition:
                raise ValueError(f"分子图验证失败：{name}")
            checks[name] = "通过"

        check("药物身份及顺序", np.array_equal(z["drug_ids"], self.shared.drugs.drug_id.to_numpy()))
        check("原子指针", atom_ptr.dtype.kind in "iu" and atom_ptr.shape == (len(self.graphs)+1,)
              and atom_ptr[0] == 0 and atom_ptr[-1] == len(z["atom_features"]) and (np.diff(atom_ptr) > 0).all())
        check("化学键指针", edge_ptr.dtype.kind in "iu" and edge_ptr.shape == atom_ptr.shape
              and edge_ptr[0] == 0 and edge_ptr[-1] == len(z["edge_features"]) and (np.diff(edge_ptr) >= 0).all())
        check("边索引格式", z["edge_index"].shape == (2, len(z["edge_features"])) and z["edge_index"].dtype.kind in "iu")
        check("节点特征维度和有限值", z["atom_features"].shape[1] == schema["atom_feature_dimension"]
              and np.isfinite(z["atom_features"]).all())
        check("边特征维度和有限值", z["edge_features"].shape[1] == schema["bond_feature_dimension"]
              and np.isfinite(z["edge_features"]).all())
        for prefix, features, fields in [
            ("原子", z["atom_features"], schema["atom_one_hot_fields_in_order"]),
            ("化学键", z["edge_features"], schema["bond_one_hot_fields_in_order"]),
        ]:
            offset = 0
            for name, categories in fields.items():
                width = len(categories) + 1
                values = features[:, offset:offset+width]
                check(f"{prefix}类别编码_{name}", np.isin(values, [0, 1]).all() and (values.sum(1) == 1).all())
                offset += width
        for i, graph in enumerate(self.graphs):
            edges, features = graph["edge_index"], graph["edge_attr"]
            check(f"药物{i}_索引及无自环", graph["drug_id"] == self.shared.drugs.iloc[i].drug_id
                  and ((edges >= 0) & (edges < len(graph["x"]))).all() and (edges[0] != edges[1]).all())
            bonds = {(int(a), int(b)): features[j] for j, (a, b) in enumerate(edges.T)}
            check(f"药物{i}_双向键及特征一致", len(bonds) == edges.shape[1] and all(
                (b, a) in bonds and np.array_equal(feature, bonds[(b, a)]) for (a, b), feature in bonds.items()))
        return {"检查数": len(checks), "检查": checks, "药物数": len(self.graphs),
                "总原子数": len(z["atom_features"]), "总有向边数": len(z["edge_features"]),
                "原子特征维度": z["atom_features"].shape[1], "化学键特征维度": z["edge_features"].shape[1],
                "每药原子数范围": [int(np.diff(atom_ptr).min()), int(np.diff(atom_ptr).max())],
                "范围说明": "验证全部冻结图的内部一致性；不重新用 RDKit（化学工具）生成结构，不构成独立化学真实性验证。"}

    def pack_graphs(self, drug_indices):
        indices = np.asarray(drug_indices)
        if indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices) or not (
            (indices >= 0) & (indices < len(self.graphs))).all():
            raise ValueError("药物图索引必须是非空、有效的一维整数数组。")
        unique, inverse = np.unique(indices, return_inverse=True)
        nodes, edges, attrs, memberships = [], [], [], []
        offset = 0
        for group, drug in enumerate(unique):
            x, edge_index, edge_attr = self.graph_tensors[drug]
            nodes.append(x)
            edges.append(edge_index + offset)
            attrs.append(edge_attr)
            memberships.append(torch.full((len(x),), group, dtype=torch.long))
            offset += len(x)
        return GraphBatch(torch.cat(nodes), torch.cat(edges, dim=1), torch.cat(attrs),
                          torch.cat(memberships), torch.as_tensor(inverse, dtype=torch.long), len(unique))

    def graph_batch(self, rows, include_target=True):
        # 复用已有适配器的身份、整型索引及越界检查；推理不需要也不读取实验答案。
        checked = rows.copy()
        if not include_target:
            checked["response"] = 0.0
        ci, di, target = self.indexed_tensors(checked)
        return self.expression[ci], self.pack_graphs(di.numpy()), target if include_target else None
