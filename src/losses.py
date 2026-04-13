#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""L1 (global path) and UT loss: L_UT,m = CE(z_m / sigma_m, y)."""

import torch
import torch.nn.functional as F

from modality_config import NUM_MODALITIES


def fuse_phead_logits_for_prediction(z_p_list, modality_visible_mask):
    """Fuse per-modality p-head logits over **visible** groups: mean → [B, C] for argmax."""
    parts = []
    for m in range(NUM_MODALITIES):
        if not modality_visible_mask[m]:
            continue
        parts.append(z_p_list[m])
    if not parts:
        return z_p_list[0] * 0
    return torch.stack(parts, dim=0).mean(dim=0)


def cross_entropy_scaled_logits(logits_scaled, target):
    """CE(softmax(logits_scaled), y) — logits already divided by temperature."""
    return F.cross_entropy(logits_scaled, target)


def loss_l1_g_head(g_logits, target):
    return F.cross_entropy(g_logits, target)


def loss_l1_aux_uncertainty(z_u_list, target, modality_visible_mask):
    """Optional: supervise each uncertainty head on visible modalities."""
    total = 0.0
    count = 0
    for m in range(NUM_MODALITIES):
        if not modality_visible_mask[m]:
            continue
        total = total + F.cross_entropy(z_u_list[m], target)
        count += 1
    if count == 0:
        return z_u_list[0].new_tensor(0.0)
    return total / count


def loss_ut_per_modality(
    logits_numerator,
    sigma_list,
    target,
    modality_visible_mask,
    detach_sigma=False,
):
    """
    Sum over visible m: CE( logits_numerator[m] / sigma_m , y ).

    logits_numerator[m]: [B, C] — use p-head logits to train p-head, or z_u for strict U-head CE.
    sigma_list[m]: [B] positive.
    modality_visible_mask: list or tensor length 7 bool.
    """
    total = logits_numerator[0].new_tensor(0.0)
    count = 0
    for m in range(NUM_MODALITIES):
        if not modality_visible_mask[m]:
            continue
        sig = sigma_list[m]
        if detach_sigma:
            sig = sig.detach()
        scaled = logits_numerator[m] / sig.unsqueeze(-1).clamp(min=1e-6)
        total = total + cross_entropy_scaled_logits(scaled, target)
        count += 1
    if count == 0:
        return total
    return total / count
