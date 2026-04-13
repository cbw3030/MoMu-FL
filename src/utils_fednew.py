#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Console + TensorBoard logging aligned with Federated-Learning-PyTorch-master/src/utils.py."""

import io
import re
from contextlib import redirect_stdout

import torch
from torch.nn import CrossEntropyLoss
from torchinfo import summary

types_pretty = {'train': 'training', 'valid': 'validation', 'test': 'test'}


def _model_summary_text(model, input_size, device):
    """torchinfo fails on modules whose forward returns tuple/list (e.g. UncertaintyHead)."""
    try:
        return str(
            summary(
                model,
                input_size,
                depth=10,
                verbose=0,
                col_names=['output_size', 'kernel_size', 'num_params', 'mult_adds'],
                device=device,
            )
        )
    except (RuntimeError, AttributeError) as ex:
        n_all = sum(p.numel() for p in model.parameters())
        n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return (
            '(torchinfo skipped: submodules return non-tensor outputs — %s)\n'
            '        Total parameters: %s\n        Trainable parameters: %s' % (ex, n_all, n_tr)
        )


def is_cuda_device(device):
    return isinstance(device, torch.device) and device.type == 'cuda' or (
        isinstance(device, str) and device.startswith('cuda')
    )


def printlog_stats(quiet, logger, loss_avg, acc_avg, acc_types, lr, round, iter, iters):
    if not quiet:
        print(f'        Iteration: {iter}', end='')
        if iters is not None:
            print(f'/{iters}', end='')
        print()
        print(f'        Learning rate: {lr}')
        if loss_avg is not None and not (isinstance(loss_avg, float) and loss_avg != loss_avg):
            print(f'        Average running loss: {loss_avg:.6f}')
        else:
            print('        Average running loss: nan')
        for typ in acc_types:
            v = acc_avg[typ]
            if v is not None:
                print(f'        Average {types_pretty[typ]} accuracy: {v:.3%}')
            else:
                print(f'        Average {types_pretty[typ]} accuracy: n/a')

    if logger is not None:
        logger.add_scalar('metrics/lr_round', lr, round)
        logger.add_scalar('metrics/lr_iter', lr, iter)
        if loss_avg is not None and not (isinstance(loss_avg, float) and loss_avg != loss_avg):
            logger.add_scalar('metrics/loss_round', loss_avg, round)
            logger.add_scalar('metrics/loss_iter', loss_avg, iter)
        for typ in acc_types:
            if acc_avg[typ] is not None:
                logger.add_scalar('metrics/accuracy_round_%s' % typ, acc_avg[typ], round)
                logger.add_scalar('metrics/accuracy_iter_%s' % typ, acc_avg[typ], iter)
        logger.flush()


def get_datasets_fig(datasets, num_examples):
    import matplotlib.pyplot as plt

    types, titles = [], []
    for typ in datasets:
        if datasets[typ] is not None:
            types.append(typ)
            titles.append(typ.capitalize())
    first = None
    for typ in types:
        first, _ = datasets[typ][0]
        break
    if isinstance(first, torch.Tensor) and first.dim() == 1:
        fig, ax = plt.subplots(1, 1)
        ax.text(
            0.5,
            0.5,
            'Tabular dataset (feature dim=%d): image grid skipped' % first.numel(),
            ha='center',
            va='center',
        )
        ax.axis('off')
        fig.tight_layout()
        return fig
    raise RuntimeError('MoMu-FL datasets_fig: expected tabular 1-D features')


def exp_details(args, model_for_summary, datasets, splits):
    if args.device == 'cpu':
        device = 'CPU'
    else:
        device = str(torch.cuda.get_device_properties(args.device))
        device = (', ' + re.sub(r'_CudaDeviceProperties\(|\)', '', device)).replace(', ', '\n            ')

    input_size = (args.train_bs,) + tuple(datasets['train'][0][0].shape)
    summ = _model_summary_text(model_for_summary, input_size, args.device)
    summ = '        ' + summ.replace('\n', '\n        ')

    f = io.StringIO()
    with redirect_stdout(f):
        print('Experiment summary:')
        print('    Algorithm:')
        print('        Framework: %s' % getattr(args, 'framework', 'momu-fl'))
        print('        Multimodal encoders + uncertainty heads + fusion g-head; local p-head; UT loss')
        _sm = float(getattr(args, 'server_momentum', 0))
        _slr = float(getattr(args, 'server_lr', 1))
        if _sm > 0:
            print(
                '        Server: FedAvgM (sample-weighted avg of client pseudo-updates; '
                'v <- avg_delta + %.4f * v, w <- w - %.4f * v)' % (_sm, _slr)
            )
        else:
            print('        Server: FedAvg (sample-weighted mean of client weights; server_momentum=0)')
        print('        Evaluation: per-client fused p-head (mean of class logits over visible modalities)')
        print(f'        Rounds: {args.rounds}')
        print(f'        Clients: {args.num_clients}')
        print(f'        Fraction of clients: {args.frac_clients}')
        print(f'        Client epochs: {args.epochs}')
        print(f'        Training batch size: {args.train_bs}')
        print(f'        MoMu-FL: lambda_u={args.lambda_u}, lambda_ut={args.lambda_ut}, ut_logits={args.ut_logits}')
        print()

        print('    Dataset and split:')
        print('        Training set:')
        print('            ' + str(datasets['train']).replace('\n', '\n            '))
        if datasets['valid'] is not None:
            print('        Validation set:')
            print('            ' + str(datasets['valid']).replace('\n', '\n            '))
        print('        Test set:')
        print('            ' + str(datasets['test']).replace('\n', '\n            '))
        if getattr(args, 'partition', None):
            print(f'        Partition preset (Non-IID): {args.partition}')
        if getattr(args, 'dataset', '') == 'multiphase_cva':
            print('        Modality: per-client random missing (7 coarse groups); union over clients always includes all 7 types')
            print(
                '            modality_hetero_p=%s, modality_hetero_min_kept=%s'
                % (args.modality_hetero_p, args.modality_hetero_min_kept)
            )
        print(f'        Identicalness (α_class / iid): {args.iid} (EMD = {splits["train"].emd["class"]})')
        print(f'        Balance (α_client / balance): {args.balance} (EMD = {splits["train"].emd["client"]})')
        print()

        print('    Optimizer (client): Adam')
        print(f'        lr={args.lr}')
        print()

        print('    Model (global g-head path, full modalities):')
        print(summ)
        print()

        print('    Other:')
        print(f'        Test batch size: {args.test_bs}')
        print(f'        Random seed: {args.seed}')
        print(f'        Device: {device}')

    return f.getvalue()
