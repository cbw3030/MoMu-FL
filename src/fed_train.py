#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Core training / eval for MoMu-FL (imported by main.py)."""

from copy import deepcopy

import numpy as np
import torch
from torch.nn import CrossEntropyLoss
from torch.utils.data import DataLoader, Subset

from losses import (
    fuse_phead_logits_for_prediction,
    loss_l1_aux_uncertainty,
    loss_l1_g_head,
    loss_ut_per_modality,
)
from modality_config import gather_modality_inputs


def train_one_client_one_epoch(
    global_net,
    p_head,
    loader,
    visible,
    opt_global,
    opt_p,
    device,
    lambda_u,
    lambda_ut,
    ut_use_phead_logits,
    detach_sigma_ut,
):
    global_net.train()
    p_head.train()
    tot_loss = 0.0
    n = 0
    nb = 0
    for x24, y in loader:
        x24 = x24.to(device)
        y = y.to(device)
        mods = gather_modality_inputs(x24, visible=visible)
        out = global_net(mods)
        z_p_list = p_head(out['h_list'])

        loss_g = loss_l1_g_head(out['g_logits'], y)
        loss_u = loss_l1_aux_uncertainty(out['z_u_list'], y, visible)
        ut_num = z_p_list if ut_use_phead_logits else out['z_u_list']
        loss_ut = loss_ut_per_modality(
            ut_num,
            out['sigma_list'],
            y,
            visible,
            detach_sigma=detach_sigma_ut,
        )
        loss = loss_g + lambda_u * loss_u + lambda_ut * loss_ut

        opt_global.zero_grad()
        opt_p.zero_grad()
        loss.backward()
        opt_global.step()
        opt_p.step()

        tot_loss += loss.item() * len(y)
        n += len(y)
        nb += 1

    loss_avg = tot_loss / max(n, 1)
    return loss_avg, n, nb


def fedavg_state_dicts(state_dicts, weights):
    out = {}
    keys = state_dicts[0].keys()
    w = np.array(weights, dtype=np.float64)
    w = w / w.sum()
    for k in keys:
        acc = None
        for sd, wi in zip(state_dicts, w):
            t = sd[k].float() * float(wi)
            acc = t if acc is None else acc + t
        out[k] = acc.to(state_dicts[0][k].dtype)
    return out


@torch.no_grad()
def eval_accuracy_loader_phead(global_net, p_head, loader, device, visible):
    """Accuracy / CE using this client's p-head (logits = mean over visible modality p-heads)."""
    if loader is None or len(loader.dataset) == 0:
        return None
    global_net.eval()
    p_head.eval()
    crit = CrossEntropyLoss().to(device)
    loss, correct, tot = 0.0, 0, 0
    for x24, y in loader:
        x24 = x24.to(device)
        y = y.to(device)
        mods = gather_modality_inputs(x24, visible=visible)
        out = global_net(mods)
        z_p_list = p_head(out['h_list'])
        logits = fuse_phead_logits_for_prediction(z_p_list, visible)
        loss += crit(logits, y).item() * len(y)
        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        tot += len(y)
    return correct / max(tot, 1), loss / max(tot, 1e-9)


def get_acc_avg(
    acc_types,
    datasets,
    splits,
    global_net,
    client_visibles,
    client_p_heads,
    device,
    test_bs,
    train_bs,
):
    """Weighted average acc over clients; predictions = each client's fused p-head logits."""
    acc_avg = {}
    for typ in acc_types:
        num_ex = 0
        weighted = 0.0
        for c in range(len(client_visibles)):
            sp = splits.get(typ)
            if sp is None:
                continue
            idxs = sp.idxs[c]
            if len(idxs) == 0:
                continue
            ds = datasets[typ]
            subset = Subset(ds, idxs)
            bs = train_bs if typ == 'train' else test_bs
            loader = DataLoader(subset, batch_size=bs, shuffle=False, num_workers=0)
            vis = client_visibles[c]
            acc_c, _ = eval_accuracy_loader_phead(global_net, client_p_heads[c], loader, device, vis)
            if acc_c is None:
                continue
            weighted += acc_c * len(idxs)
            num_ex += len(idxs)
        acc_avg[typ] = weighted / num_ex if num_ex > 0 else None
    return acc_avg
