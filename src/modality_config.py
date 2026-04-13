#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""7 coarse modalities for Multiphase CVA 24-D features (column indices 0..23)."""

import numpy as np

MULTIPHASE_CVA_DIM = 24

MODALITY_GROUPS = {
    'pressure': (0, 1, 2, 3, 4, 5, 6, 23),
    'flow': (7, 8, 9, 11),
    'level': (10, 18),
    'density': (12, 13, 14),
    'temperature': (15, 16, 17),
    'valve': (19, 20, 21),
    'current': (22,),
}

ALL_GROUPS = ('pressure', 'flow', 'level', 'density', 'temperature', 'valve', 'current')

NUM_MODALITIES = len(ALL_GROUPS)


def build_feature_mask(kept_groups):
    """1.0 = keep column after normalization; 0.0 = missing (coarse group names)."""
    m = np.zeros(MULTIPHASE_CVA_DIM, dtype=np.float32)
    for g in kept_groups:
        for i in MODALITY_GROUPS[g]:
            m[i] = 1.0
    return m


def federation_covers_all_groups(masks):
    for g in ALL_GROUPS:
        idxs = MODALITY_GROUPS[g]
        if not any(any(float(m[i]) > 0.5 for i in idxs) for m in masks):
            return False
    return True


def sample_client_modality_masks(num_clients, dropout_p, seed, min_modalities_kept=2):
    dropout_p = float(np.clip(dropout_p, 0.0, 1.0))
    min_modalities_kept = max(1, min(int(min_modalities_kept), len(ALL_GROUPS)))
    masks = []
    for c in range(num_clients):
        rng = np.random.RandomState(int(seed) + 1000003 * c)
        kept = [g for g in ALL_GROUPS if rng.rand() >= dropout_p]
        dropped = [g for g in ALL_GROUPS if g not in kept]
        while len(kept) < min_modalities_kept and dropped:
            j = int(rng.randint(len(dropped)))
            kept.append(dropped.pop(j))
        if len(kept) == 0:
            kept = [ALL_GROUPS[int(rng.randint(len(ALL_GROUPS)))]]
        masks.append(build_feature_mask(tuple(kept)))

    rng_cov = np.random.RandomState(int(seed) + 777777)
    for g in ALL_GROUPS:
        idxs = MODALITY_GROUPS[g]
        if any(any(float(m[i]) > 0.5 for i in idxs) for m in masks):
            continue
        c = int(rng_cov.randint(0, max(1, num_clients)))
        for i in idxs:
            masks[c][i] = 1.0

    assert federation_covers_all_groups(masks)
    return masks


def visibility_from_feature_mask(mask24):
    """7 bool for ALL_GROUPS: modality visible iff any of its dims active in mask24."""
    mask24 = np.asarray(mask24, dtype=np.float32).reshape(-1)
    vis = []
    for g in ALL_GROUPS:
        idxs = MODALITY_GROUPS[g]
        vis.append(any(mask24[i] > 0.5 for i in idxs))
    return vis


def modality_feature_indices():
    """List of 7 index tuples in ALL_GROUPS order."""
    return [MODALITY_GROUPS[g] for g in ALL_GROUPS]


def build_group_mask_tensor(kept_group_names, device, dtype):
    """Binary mask [24] for full feature vector (1 = kept modality groups)."""
    m = np.zeros(MULTIPHASE_CVA_DIM, dtype=np.float32)
    for g in kept_group_names:
        for i in MODALITY_GROUPS[g]:
            m[i] = 1.0
    import torch

    return torch.as_tensor(m, device=device, dtype=dtype)


def gather_modality_inputs(x24, visible=None):
    """Split x24 [B,24] into 7 modality tensors. visible: list of 7 bool (ALL_GROUPS order); False → zeros."""
    import torch

    outs = []
    for mi, idxs in enumerate(modality_feature_indices()):
        idx = torch.tensor(idxs, device=x24.device, dtype=torch.long)
        part = x24.index_select(1, idx)
        if visible is not None and not bool(visible[mi]):
            part = part * 0
        outs.append(part)
    return outs
