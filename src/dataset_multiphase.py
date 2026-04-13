#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Load Multiphase CVA 24-D .mat data (same layout as Federated-Learning-PyTorch-master)."""

from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
from sklearn.model_selection import train_test_split


def _load_cva_case_study_arrays(root):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError('CVA dataset root not found: %s' % root)

    chunks_x, chunks_y = [], []

    tr_path = root / 'Training.mat'
    if tr_path.is_file():
        tr = sio.loadmat(tr_path)
        for key in ('T1', 'T2', 'T3'):
            if key not in tr:
                continue
            x = np.asarray(tr[key], dtype=np.float64)
            if x.ndim != 2:
                continue
            chunks_x.append(x)
            chunks_y.append(np.zeros(len(x), dtype=np.int64))

    for k in range(1, 20):
        fp = root / ('FaultyCase%d.mat' % k)
        if not fp.is_file():
            continue
        d = sio.loadmat(fp)
        for key, arr in d.items():
            if key.startswith('__') or key.startswith('EvoFault'):
                continue
            if not key.startswith('Set'):
                continue
            x = np.asarray(arr, dtype=np.float64)
            if x.ndim != 2:
                continue
            chunks_x.append(x)
            chunks_y.append(np.full(len(x), k, dtype=np.int64))

    if not chunks_x:
        raise ValueError('No samples found under %s' % root)

    X = np.vstack(chunks_x)
    y = np.concatenate(chunks_y)
    return X, y


class TabularTorchDataset(torch.utils.data.Dataset):
    """Compatible with Federated-Learning-PyTorch-master sampling.get_splits (.targets, .classes)."""

    def __init__(self, X, y, idxs, mean, std, name='MultiphaseCVA'):
        self.X = np.asarray(X, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.int64)
        self.idxs = np.asarray(idxs, dtype=np.int64)
        self.mean = np.asarray(mean, dtype=np.float32).reshape(-1)
        self.std = np.maximum(np.asarray(std, dtype=np.float32).reshape(-1), 1e-6)
        self.name = name
        self.classes = ['class_%d' % i for i in range(int(self.y.max()) + 1)]
        self.targets = self.y[self.idxs]

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, i):
        j = int(self.idxs[i])
        x = (self.X[j] - self.mean) / self.std
        return torch.from_numpy(x), int(self.y[j])

    def __str__(self):
        dist = [(self.targets == c).sum() for c in range(len(self.classes))]
        return (
            'Name: %s\n' % self.name
            + 'Number of samples: %d\n' % len(self)
            + 'Class distribution: %s\n' % dist
            + 'Feature dimension: %d\n' % self.X.shape[1]
            + 'Augmentation: None\n'
            + 'Normalization: z-score (train statistics)'
        )


def get_multiphase_dataloaders(
    root=None,
    test_frac=0.2,
    batch_size=64,
    seed=0,
    num_workers=0,
):
    if root is None:
        root = (
            Path(__file__).resolve().parent.parent.parent
            / 'Federated-Learning-PyTorch-master'
            / 'MultiphaseFlowFacilitydataset'
            / 'CVACaseStudy'
        )
    X, y = _load_cva_case_study_arrays(root)
    n = len(y)
    idx_all = np.arange(n)
    train_idx, test_idx = train_test_split(
        idx_all, test_size=test_frac, stratify=y, random_state=seed
    )
    mean = X[train_idx].mean(axis=0)
    std = X[train_idx].std(axis=0)

    train_ds = TabularTorchDataset(X, y, train_idx, mean, std)
    test_ds = TabularTorchDataset(X, y, test_idx, mean, std)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    num_classes = int(y.max()) + 1
    return train_loader, test_loader, num_classes


def get_multiphase_datasets_dict(root=None, test_frac=0.2, seed=0, dataset_args=None):
    """{'train','valid','test'} for get_splits (valid None)."""
    da = dataset_args or {}
    if root is None:
        root = da.get('root')
    if root is None:
        root = (
            Path(__file__).resolve().parent.parent.parent
            / 'Federated-Learning-PyTorch-master'
            / 'MultiphaseFlowFacilitydataset'
            / 'CVACaseStudy'
        )
    root = Path(root)
    test_frac = float(da.get('test_frac', test_frac))
    X, y = _load_cva_case_study_arrays(root)
    idx_all = np.arange(len(y))
    train_idx, test_idx = train_test_split(
        idx_all, test_size=test_frac, stratify=y, random_state=seed
    )
    mean = X[train_idx].mean(axis=0)
    std = X[train_idx].std(axis=0)
    train_ds = TabularTorchDataset(X, y, train_idx, mean, std)
    test_ds = TabularTorchDataset(X, y, test_idx, mean, std)
    num_classes = int(y.max()) + 1
    return {'train': train_ds, 'valid': None, 'test': test_ds}, num_classes, X, y, mean, std
