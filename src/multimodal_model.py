#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Global backbone: 7 encoders, 7 uncertainty heads (logits + sigma), fusion, g-head."""

import torch
from torch import nn
import torch.nn.functional as F

from modality_config import gather_modality_inputs, modality_feature_indices, NUM_MODALITIES


class ModalityEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, emb_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, emb_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UncertaintyHead(nn.Module):
    """Per modality: class logits z_m and positive uncertainty scale sigma_m (per sample)."""

    def __init__(self, emb_dim, num_classes):
        super().__init__()
        self.logits = nn.Linear(emb_dim, num_classes)
        self.sigma_raw = nn.Linear(emb_dim, 1)

    def forward(self, h):
        z = self.logits(h)
        sigma = F.softplus(self.sigma_raw(h)) + 1e-3
        return z, sigma.squeeze(-1)


class FusionGHead(nn.Module):
    def __init__(self, emb_dim, num_classes, hidden=128):
        super().__init__()
        in_f = emb_dim * NUM_MODALITIES
        self.net = nn.Sequential(
            nn.Linear(in_f, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, h_stacked):
        # h_stacked: [B, M * emb_dim]
        return self.net(h_stacked)


class GlobalMultimodalBackbone(nn.Module):
    """Encoders + uncertainty heads + fusion + g-head (federated global)."""

    def __init__(self, num_classes, emb_dim=32, enc_hidden=64, fusion_hidden=128):
        super().__init__()
        self.num_classes = num_classes
        self.emb_dim = emb_dim
        idxs = modality_feature_indices()
        self.encoders = nn.ModuleList(
            ModalityEncoder(len(ix), enc_hidden, emb_dim) for ix in idxs
        )
        self.u_heads = nn.ModuleList(UncertaintyHead(emb_dim, num_classes) for _ in idxs)
        self.fusion_g = FusionGHead(emb_dim, num_classes, hidden=fusion_hidden)

    def forward(self, modality_inputs):
        """
        modality_inputs: list of 7 tensors [B, d_m], zeros for missing modalities.
        Returns dict with keys: h (list of 7), z_u, sigma, g_logits, h_cat
        """
        h_list = []
        z_u_list = []
        sigma_list = []
        for enc, uh, xm in zip(self.encoders, self.u_heads, modality_inputs):
            h = enc(xm)
            z, sig = uh(h)
            h_list.append(h)
            z_u_list.append(z)
            sigma_list.append(sig)
        h_cat = torch.cat(h_list, dim=1)
        g_logits = self.fusion_g(h_cat)
        return {
            'h_list': h_list,
            'z_u_list': z_u_list,
            'sigma_list': sigma_list,
            'g_logits': g_logits,
            'h_cat': h_cat,
        }


class PersonalizedPHead(nn.Module):
    """Local: one classifier per modality on top of h_m (only used for UT loss path)."""

    def __init__(self, num_classes, emb_dim=32):
        super().__init__()
        self.heads = nn.ModuleList(nn.Linear(emb_dim, num_classes) for _ in range(NUM_MODALITIES))

    def forward(self, h_list):
        return [head(h) for head, h in zip(self.heads, h_list)]


class GlobalBackboneForGraph(nn.Module):
    """Wraps backbone for TensorBoard add_graph: input [B, 24] full modalities."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, x24):
        mods = gather_modality_inputs(x24, visible=[True] * NUM_MODALITIES)
        return self.backbone(mods)['g_logits']
