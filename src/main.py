#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MoMu-FL: Momentum-driven Multimodal Federated Learning (FedAvgM on server).
Console + runs/ + save/ layout aligned with Federated-Learning-PyTorch-master/src/main.py.
Run from this directory:  python main.py ...
"""

import os
import sys

# Local imports when started via repo-root main.py (run_path) or any cwd.
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import random
import re
import types
from copy import deepcopy
from datetime import timedelta
from os import environ, makedirs
from time import time

import numpy as np
import torch
from torch import optim

from dataset_multiphase import get_multiphase_datasets_dict
from fed_train import fedavg_state_dicts, get_acc_avg, train_one_client_one_epoch
from modality_config import sample_client_modality_masks, visibility_from_feature_mask
from multimodal_model import GlobalBackboneForGraph, GlobalMultimodalBackbone, PersonalizedPHead
from options_fednew import args_parser
from sampling import get_splits, get_splits_fig
from torch.utils.data import Subset

from utils_fednew import exp_details, get_datasets_fig, is_cuda_device, printlog_stats


def _patch_distutils_for_tensorboard():
    """TensorBoard expects distutils.version.LooseVersion (broken on Python 3.12+ without setuptools)."""
    try:
        import distutils as _distutils
    except ImportError:
        _distutils = types.ModuleType('distutils')
        sys.modules['distutils'] = _distutils

    if not getattr(_distutils, 'version', None) or not hasattr(_distutils.version, 'LooseVersion'):
        try:
            from setuptools._distutils.version import LooseVersion as _LooseVersion
        except ImportError:
            from distutils.version import LooseVersion as _LooseVersion
        _v = types.ModuleType('version')
        _v.LooseVersion = _LooseVersion
        _distutils.version = _v


def _tensorboard_pil_shim():
    from PIL import Image as _PILImage

    if not hasattr(_PILImage, 'ANTIALIAS'):
        try:
            _PILImage.ANTIALIAS = _PILImage.Resampling.LANCZOS
        except AttributeError:
            _PILImage.ANTIALIAS = _PILImage.LANCZOS


def _client_visible_list(mask24_np):
    return visibility_from_feature_mask(mask24_np)


if __name__ == '__main__':
    start_time = time()
    args = args_parser()

    if args.seed is not None:
        environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)

    if is_cuda_device(args.device):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    datasets, num_classes, _X, _y, _mean, _std = get_multiphase_datasets_dict(
        seed=args.seed, dataset_args=args.dataset_args
    )
    splits = get_splits(datasets, args.num_clients, args.iid, args.balance)

    datasets_actual = {}
    for dataset_type in splits:
        if splits[dataset_type] is not None:
            idxs = []
            for client_id in splits[dataset_type].idxs:
                idxs += splits[dataset_type].idxs[client_id]
            datasets_actual[dataset_type] = Subset(datasets[dataset_type], idxs)
        else:
            datasets_actual[dataset_type] = None

    acc_types = ['train', 'test'] if datasets_actual['valid'] is None else ['train', 'valid']

    device = torch.device(args.device)
    global_net = GlobalMultimodalBackbone(num_classes=num_classes).to(device)
    model_for_graph = GlobalBackboneForGraph(global_net).to(device)

    client_masks = sample_client_modality_masks(
        args.num_clients,
        args.modality_hetero_p,
        args.seed,
        args.modality_hetero_min_kept,
    )
    client_visibles = [_client_visible_list(m) for m in client_masks]
    client_p_heads = [
        PersonalizedPHead(num_classes=num_classes).to(device) for _ in range(args.num_clients)
    ]

    summary = exp_details(args, model_for_graph, datasets, splits)
    print('\n' + summary)

    logger = None
    if not args.no_log:
        try:
            _patch_distutils_for_tensorboard()
            _tensorboard_pil_shim()
            from torch.utils.tensorboard import SummaryWriter

            run_dir = os.path.abspath(os.path.join(_SRC_DIR, 'runs', args.name))
            makedirs(run_dir, exist_ok=True)
            logger = SummaryWriter(run_dir)
            # Smoke-test: if path is invalid/too long on Windows, fail early and disable TensorBoard cleanly.
            logger.add_text('startup', 'ok')
            logger.flush()
            logger.add_text('Experiment summary', re.sub('^', '    ', re.sub('\n', '\n    ', summary)))
            splits_fig = get_splits_fig(splits, args.iid, args.balance)
            logger.add_figure('Splits', splits_fig)
            ds_fig = get_datasets_fig(datasets_actual, args.train_bs)
            logger.add_figure('Datasets', ds_fig)
            fake = torch.zeros((1, 24), device=args.device)
            try:
                logger.add_graph(model_for_graph, fake)
            except Exception as ex:
                logger.add_text('add_graph', 'skipped: %s' % ex)
        except Exception as ex:
            if not args.quiet:
                print(
                    'Warning: TensorBoard disabled (%s). '
                    'Training continues without runs/. Use --no_log to hide this, or install tensorboard when PyPI/SSL works.'
                    % ex
                )
            logger = None

    m = max(int(args.frac_clients * args.num_clients), 1)

    acc_avg = get_acc_avg(
        acc_types,
        datasets,
        splits,
        global_net,
        client_visibles,
        client_p_heads,
        device,
        args.test_bs,
        args.train_bs,
    )
    acc_avg_best = acc_avg[acc_types[1]]

    if not args.quiet:
        print('Training:')
        print('    Round: 0' + '/%d' % args.rounds)
    loss_avg = float('nan')
    printlog_stats(args.quiet, logger, loss_avg, acc_avg, acc_types, args.lr, 0, 0, None)

    init_end_time = time()
    iter_total = 0
    server_velocity = None

    for round in range(args.rounds):
        if not args.quiet:
            print('    Round: %d/%d' % (round + 1, args.rounds))

        old_global_sd = {k: t.clone() for k, t in global_net.state_dict().items()}

        client_ids = np.random.choice(range(args.num_clients), m, replace=False, p=None)

        client_sds = []
        weights = []
        loss_tot = 0.0
        max_iters = 0

        for i, client_id in enumerate(client_ids):
            if not args.quiet:
                print('        Client: %d (%d/%d)' % (client_id, i + 1, m))

            train_idxs = splits['train'].idxs[client_id]
            if len(train_idxs) == 0:
                if not args.quiet:
                    print('            No data!')
                continue

            subnet = GlobalMultimodalBackbone(num_classes=num_classes).to(device)
            subnet.load_state_dict(deepcopy(global_net.state_dict()))
            vis = client_visibles[client_id]
            subset = Subset(datasets['train'], train_idxs)
            loader_c = torch.utils.data.DataLoader(
                subset, batch_size=args.train_bs, shuffle=True, num_workers=args.num_workers
            )
            opt_g = optim.Adam(subnet.parameters(), lr=args.lr)
            opt_p = optim.Adam(client_p_heads[client_id].parameters(), lr=args.lr)

            iters_client = 0
            last_loss = float('nan')
            n_samples = len(subset)

            for _ep in range(args.epochs):
                last_loss, _n, nb = train_one_client_one_epoch(
                    subnet,
                    client_p_heads[client_id],
                    loader_c,
                    vis,
                    opt_g,
                    opt_p,
                    device,
                    args.lambda_u,
                    args.lambda_ut,
                    ut_use_phead_logits=(args.ut_logits == 'phead'),
                    detach_sigma_ut=args.ut_detach_sigma,
                )
                iters_client += nb

            max_iters = max(max_iters, iters_client)
            client_sds.append(deepcopy(subnet.state_dict()))
            weights.append(n_samples)
            if not (isinstance(last_loss, float) and last_loss != last_loss):
                loss_tot += last_loss * n_samples

        iter_total += max_iters
        if sum(weights) > 0 and loss_tot == loss_tot:
            loss_avg = loss_tot / sum(weights)
        else:
            loss_avg = float('nan')

        if len(client_sds) > 0:
            # FedAvgM (aligned with Federated-Learning-PyTorch-master): pseudo-update delta = w_global - w_k.
            update_list = [
                {k: old_global_sd[k] - new_sd[k] for k in old_global_sd}
                for new_sd in client_sds
            ]
            update_avg = fedavg_state_dicts(update_list, weights)
            if server_velocity is None:
                server_velocity = deepcopy(update_avg)
            else:
                for k in server_velocity:
                    server_velocity[k] = update_avg[k] + server_velocity[k] * args.server_momentum
            new_global = {
                k: old_global_sd[k] - server_velocity[k] * args.server_lr
                for k in old_global_sd
            }
            global_net.load_state_dict(new_global)

        if round % args.server_stats_every == 0:
            acc_avg = get_acc_avg(
                acc_types,
                datasets,
                splits,
                global_net,
                client_visibles,
                client_p_heads,
                device,
                args.test_bs,
                args.train_bs,
            )
            t_acc = acc_avg.get(acc_types[1])
            if t_acc is not None and (acc_avg_best is None or t_acc > acc_avg_best):
                acc_avg_best = t_acc

        checkpoint = {
            'args': args,
            'model_state_dict': global_net.state_dict(),
            'client_p_heads_state_dicts': [ph.state_dict() for ph in client_p_heads],
            'server_velocity': deepcopy(server_velocity) if server_velocity is not None else None,
            'last_round': round,
            'iter': iter_total,
            'acc_avg_best': acc_avg_best,
            'torch_rng_state': torch.get_rng_state(),
            'numpy_rng_state': np.random.get_state(),
            'python_rng_state': random.getstate(),
        }
        if not args.no_save:
            makedirs('save', exist_ok=True)
            torch.save(checkpoint, 'save/%s' % args.name)

        if round % args.server_stats_every == 0:
            printlog_stats(
                args.quiet, logger, loss_avg, acc_avg, acc_types, args.lr, round + 1, iter_total, None
            )

    train_end_time = time()

    acc_avg = get_acc_avg(
        ['test'],
        datasets,
        splits,
        global_net,
        client_visibles,
        client_p_heads,
        device,
        args.test_bs,
        args.train_bs,
    )

    print('\nResults:')
    if acc_avg.get('test') is not None:
        print(
            '    Average test accuracy (p-head, mean logits over visible modalities): {0:.3%}'.format(
                acc_avg['test']
            )
        )
    else:
        print('    Average test accuracy: n/a')
    print('    Train time: %s' % timedelta(seconds=int(train_end_time - init_end_time)))
    print('    Total time: %s' % timedelta(seconds=int(time() - start_time)))

    if logger is not None:
        logger.close()
