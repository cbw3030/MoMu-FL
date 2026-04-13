#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""CLI for **MoMu-FL** framework (Momentum-driven Multimodal Federated Learning)."""

import argparse
import re
import sys
from ast import literal_eval
from datetime import datetime

import torch

_DEFAULT_NUM_WORKERS = 0 if sys.platform == 'win32' else 4


def _device_arg_defaults():
    if torch.cuda.is_available():
        choices = ['cuda:%d' % i for i in range(torch.cuda.device_count())] + ['cpu']
        default = 'cuda:0'
    else:
        choices = ['cpu']
        default = 'cpu'
    return default, choices


def _partition_name(args):
    if getattr(args, 'partition', None):
        # Short aliases to keep Windows paths short.
        _alias = {
            'label_skew_strong': 'lss',
        }
        return _alias.get(args.partition, args.partition)
    if args.iid == float('inf') and args.balance == float('inf'):
        return 'iid'
    return 'custom'


def build_auto_run_name(args):
    ts = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    ds = re.sub(r'[^\w\-.]', '_', args.dataset)
    md = re.sub(r'[^\w\-.]', '_', args.model)
    pt = _partition_name(args)
    fw = re.sub(r'[^\w\-.]', '_', getattr(args, 'framework', 'momu-fl'))
    k = args.num_clients
    r = args.rounds
    rnd = 'R%d' % r if r < sys.maxsize // 4 else 'Rmax'
    ep = args.epochs
    parts = [ts, 'fw_' + fw, 'ds_' + ds, 'md_' + md, 'pt_' + pt]
    if getattr(args, 'dataset', '') == 'multiphase_cva':
        p100 = max(0, min(99, int(round(float(getattr(args, 'modality_hetero_p', 0)) * 100))))
        parts.append('mmhet_p%d_mk%d' % (p100, int(getattr(args, 'modality_hetero_min_kept', 2))))
    sm100 = max(0, min(99, int(round(float(getattr(args, 'server_momentum', 0)) * 100))))
    parts += ['srvM%d' % sm100, 'K' + str(k), rnd, 'E' + str(ep)]
    name = '__'.join(parts)
    name = re.sub(r'[<>:"/\\|?*]', '_', name)
    return name


def args_str_to_dict(s):
    d = {}
    if s is None or not str(s).strip():
        return d
    for arg in str(s).replace(' ', '').split(','):
        if not arg:
            continue
        kv = arg.split('=')
        d[kv[0]] = literal_eval(kv[1])
    return d


def args_parser():
    usage = 'python main.py [ARGUMENTS]'
    parser = argparse.ArgumentParser(
        prog='main.py', usage=usage, add_help=False,
        formatter_class=lambda prog: argparse.ArgumentDefaultsHelpFormatter(prog),
    )

    args_algo = parser.add_argument_group('algorithm arguments')
    args_algo.add_argument('--rounds', type=int, default=200, help='communication rounds')
    args_algo.add_argument('--num_clients', '-K', type=int, default=100, help='number of clients')
    args_algo.add_argument('--frac_clients', '-C', type=float, default=0.1, help='fraction selected per round')
    args_algo.add_argument('--train_bs', '-B', type=int, default=50, help='client training batch size')
    args_algo.add_argument('--epochs', '-E', type=int, default=5, help='client local epochs')
    args_algo.add_argument(
        '--framework',
        type=str,
        default='momu-fl',
        help='framework name (run name tag; default momu-fl)',
    )
    args_algo.add_argument(
        '--server_lr',
        type=float,
        default=1.0,
        help='server-side step on momentum buffer v (same as Federated-Learning-PyTorch-master)',
    )
    args_algo.add_argument(
        '--server_momentum',
        type=float,
        default=0.9,
        help='FedAvgM: v=avg_delta + momentum*v; use 0 for plain FedAvg (weighted mean of client weights)',
    )

    args_ds = parser.add_argument_group('dataset and split arguments')
    args_ds.add_argument('--dataset', type=str, default='multiphase_cva', help='dataset name (run name tag)')
    args_ds.add_argument('--model', type=str, default='mlp_tabular', help='run name tag (backbone descriptor)')
    args_ds.add_argument('--dataset_args', type=str, default='test_frac=0.2', help='e.g. root=path,test_frac=0.2')
    args_ds.add_argument('--frac_valid', type=float, default=0, help='(not used; valid=None)')
    args_ds.add_argument('--iid', type=float, default=float('inf'), help='class Dirichlet; inf=IID')
    args_ds.add_argument('--balance', type=float, default=float('inf'), help='client size Dirichlet; inf=equal')
    args_ds.add_argument(
        '--partition',
        type=str,
        default=None,
        choices=['label_skew', 'label_skew_strong', 'pathological', 'qty_skew', 'qty_label_skew'],
        help='Non-IID preset (overwrites iid/balance)',
    )
    args_ds.add_argument('--modality_hetero_p', type=float, default=0.35)
    args_ds.add_argument('--modality_hetero_min_kept', type=int, default=2)

    args_fn = parser.add_argument_group('MoMu-FL loss / multimodal')
    args_fn.add_argument('--lr', type=float, default=1e-3, help='Adam lr for client optimizers')
    args_fn.add_argument('--lambda_u', type=float, default=0.5)
    args_fn.add_argument('--lambda_ut', type=float, default=0.5)
    args_fn.add_argument('--ut_logits', type=str, default='phead', choices=('phead', 'uncertainty'))
    args_fn.add_argument('--ut_detach_sigma', action='store_true')

    args_out = parser.add_argument_group('output arguments')
    args_out.add_argument('--server_stats_every', type=int, default=1)
    args_out.add_argument('--name', type=str, default=None, help='save/ and runs/ folder name')
    args_out.add_argument(
        '--no_log',
        action='store_true',
        help='disable TensorBoard (use if tensorboard is not installed or PyPI/SSL blocks install)',
    )
    args_out.add_argument('--no_save', action='store_true', help='disable checkpoints')
    args_out.add_argument('--quiet', '-q', action='store_true')

    args_ot = parser.add_argument_group('other arguments')
    args_ot.add_argument('--test_bs', type=int, default=256)
    args_ot.add_argument('--seed', type=int, default=0)
    _dd, _dc = _device_arg_defaults()
    args_ot.add_argument('--device', type=str, default=_dd, choices=_dc)
    args_ot.add_argument('--num_workers', type=int, default=_DEFAULT_NUM_WORKERS)
    args_ot.add_argument('--help', '-h', action='store_true')

    args = parser.parse_args()
    if args.help:
        parser.print_help()
        sys.exit(0)

    args.iters = None

    args.dataset_args = args_str_to_dict(args.dataset_args)
    args.modality_hetero_p = max(0.0, min(1.0, float(args.modality_hetero_p)))
    args.modality_hetero_min_kept = max(1, min(7, int(args.modality_hetero_min_kept)))

    _presets = {
        'label_skew': (0.5, float('inf')),
        'label_skew_strong': (0.1, float('inf')),
        'pathological': (0, float('inf')),
        'qty_skew': (float('inf'), 0.5),
        'qty_label_skew': (0.5, 0.5),
    }
    if args.partition is not None:
        args.iid, args.balance = _presets[args.partition]

    args.framework = str(args.framework).strip() or 'momu-fl'
    args.server_lr = float(args.server_lr)
    args.server_momentum = max(0.0, float(args.server_momentum))

    if args.name is None:
        args.name = build_auto_run_name(args)

    return args
