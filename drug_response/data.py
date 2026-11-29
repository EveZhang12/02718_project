"""Frozen registries, safe label-free inference and disconnected graph batching."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024**2), b''):
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class GraphBatch:
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    node_graph: torch.Tensor
    row_graph: torch.Tensor
    graph_count: int


class Dataset:
    def __init__(self, root=ROOT/'data/shared_data_v1', verify=True):
        self.root = Path(root)
        self.manifest = json.loads((self.root/'manifest.json').read_text(encoding='utf-8'))
        if verify:
            for name, expected in self.manifest['output_sha256'].items():
                if digest(self.root/name) != expected:
                    raise ValueError(f'Frozen data changed: {name}')
        self.cells = pd.read_csv(self.root/'cells.csv')
        self.drugs = pd.read_csv(self.root/'drugs.csv')
        e = np.load(self.root/'expression_features.npz', allow_pickle=False)
        f = np.load(self.root/'drug_fingerprints.npz', allow_pickle=False)
        assert np.array_equal(e['cell_ids'], self.cells.cell_id)
        assert np.array_equal(f['drug_ids'], self.drugs.drug_id)
        self.expression = torch.from_numpy(e['X'].copy())
        self.genes = e['genes']
        self.fingerprints = torch.from_numpy(f['X'].astype(np.float32))
        assert torch.isfinite(self.expression).all()
        self._graphs = None
        self._graph_arrays = None

    def rows(self, split):
        filename = 'CTRPv2_external_groups.csv' if split == 'external' else f'GDSC2_{split}.csv'
        return pd.read_csv(self.root/filename, dtype={'pubchem_id': 'string'})

    def indices(self, rows):
        ci, di = rows.cell_index.to_numpy(), rows.drug_index.to_numpy()
        for indices, registry, ids in [(ci, self.cells, rows.cell_id), (di, self.drugs, rows.drug_id)]:
            if indices.dtype.kind not in 'iu' or not ((indices >= 0) & (indices < len(registry))).all():
                raise ValueError('Feature indices must be valid integers.')
            col = 'cell_id' if registry is self.cells else 'drug_id'
            if not np.array_equal(registry[col].to_numpy()[indices], ids):
                raise ValueError('Identity and feature index disagree.')
        return torch.as_tensor(ci.copy(), dtype=torch.long), torch.as_tensor(di.copy(), dtype=torch.long)

    def graphs(self):
        if self._graphs is None:
            z = np.load(self.root/'drug_graphs.npz', allow_pickle=False)
            assert np.array_equal(z['drug_ids'], self.drugs.drug_id)
            self._graphs = []
            for i in range(len(self.drugs)):
                a,b = z['atom_ptr'][i:i+2]; u,v = z['edge_ptr'][i:i+2]
                self._graphs.append((torch.from_numpy(z['atom_features'][a:b].copy()),
                    torch.from_numpy((z['edge_index'][:,u:v]-a).copy()),
                    torch.from_numpy(z['edge_features'][u:v].copy())))
        return self._graphs

    def pack_graphs(self, indices):
        unique, inverse = np.unique(np.asarray(indices), return_inverse=True)
        xs, es, attrs, memberships = [], [], [], []
        offset = 0
        for group, i in enumerate(unique):
            x,e,a = self.graphs()[i]
            xs.append(x); es.append(e+offset); attrs.append(a)
            memberships.append(torch.full((len(x),), group, dtype=torch.long))
            offset += len(x)
        return GraphBatch(torch.cat(xs), torch.cat(es,1), torch.cat(attrs), torch.cat(memberships),
                          torch.tensor(inverse, dtype=torch.long), len(unique))

    def feature_signature(self, method):
        names = ['cells.csv','drugs.csv','expression_features.npz','expression_preprocessor.npz']
        names += ['drug_graphs.npz','chemical_feature_schema.json'] if method == 'model3' else ['drug_fingerprints.npz']
        return {n: digest(self.root/n) for n in names}
