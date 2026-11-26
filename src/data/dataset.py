"""Patient-partitioned manual ED/ES data, with an optional RAM preprocessing cache."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from .io import read_pair
from .preprocessing import preprocess
from .augmentation import paired_affine


class CamusDataset(Dataset):
    def __init__(self, data_root, manifest, split, size=(256,256), cache=True,
                 augmentation=False, seed=42, limit_patients=None):
        if split not in {"training","validation","testing"}:
            raise ValueError("Unknown split")
        self.root = Path(data_root)
        all_rows = pd.read_csv(manifest)
        if all_rows.groupby("patient")["split"].nunique().max() != 1:
            raise ValueError("Patient leakage in manifest")
        self.rows = all_rows[all_rows.split == split].copy()
        if limit_patients is not None:
            allowed = sorted(self.rows.patient.unique())[:int(limit_patients)]
            self.rows = self.rows[self.rows.patient.isin(allowed)].copy()
        self.rows = self.rows.reset_index(drop=True)
        if self.rows.empty or not self.rows.phase.isin(["ED","ES"]).all():
            raise ValueError("No valid manual ED/ES pairs")
        if self.rows[["patient","view","phase"]].duplicated().any():
            raise ValueError("Duplicate annotated pair")
        self.size = tuple(size)
        self.augmentation = augmentation and split == "training"
        self.rng = np.random.default_rng(seed)
        self.cache = None
        if cache:
            self.cache = []
            for i in range(len(self.rows)):
                self.cache.append(self._load(i))
                if (i+1)%200 == 0:
                    print(f"Cached {split}: {i+1}/{len(self.rows)}",flush=True)

    def _load(self,index):
        row = self.rows.iloc[index]
        x,y,_ = read_pair(self.root/row.image,self.root/row["mask"])
        x,y = preprocess(x,y,self.size)
        return x,y

    def __len__(self): return len(self.rows)

    def __getitem__(self,index):
        item = self.cache[index] if self.cache is not None else self._load(index)
        x,y = item[:2]
        if self.augmentation: x,y = paired_affine(x,y,self.rng)
        result = {"image":torch.from_numpy(np.ascontiguousarray(x)),
                  "mask":torch.from_numpy(np.ascontiguousarray(y)).long(), "index":index}
        return result
