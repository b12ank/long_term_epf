import argparse
import random

import numpy as np
import torch
import torch.backends

from pipelines._shared import (
    DATASETS_CONFIG,
    MODEL_CONFIGS,
    COMMON_ARGS,
)


def _build_run_parser():
    parser = argparse.ArgumentParser(description='TimesNet')
    parser.add_argument('--task_name', type=str, default='long_term_forecast')
    parser.add_argument('--is_training', type=int, default=1)
    parser.add_argument('--model_id', type=str, default='test')
    parser.add_argument('--model', type=str, default='Autoformer')
    parser.add_argument('--data', type=str, default='ETTh1')
    parser.add_argument('--root_path', type=str, default='./data/ETT/')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv')
    parser.add_argument('--features', type=str, default='M')
    parser.add_argument('--target', type=str, default='OT')
    parser.add_argument('--freq', type=str, default='h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/')
    parser.add_argument('--seq_len', type=int, default=96)
    parser.add_argument('--label_len', type=int, default=48)
    parser.add_argument('--pred_len', type=int, default=96)
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly')
    parser.add_argument('--inverse', action='store_true', default=False)
    parser.add_argument('--production', action='store_true', default=False)
    parser.add_argument('--predict_date', type=str, default=None)
    parser.add_argument('--mask_rate', type=float, default=0.25)
    parser.add_argument('--anomaly_ratio', type=float, default=0.25)
    parser.add_argument('--expand', type=int, default=2)
    parser.add_argument('--d_conv', type=int, default=4)
    parser.add_argument('--tv_dt', type=int, default=0)
    parser.add_argument('--tv_B', type=int, default=0)
    parser.add_argument('--tv_C', type=int, default=0)
    parser.add_argument('--use_D', type=int, default=0)
    parser.add_argument('--top_k', type=int, default=5)
    parser.add_argument('--num_kernels', type=int, default=6)
    parser.add_argument('--enc_in', type=int, default=7)
    parser.add_argument('--dec_in', type=int, default=7)
    parser.add_argument('--c_out', type=int, default=7)
    parser.add_argument('--d_model', type=int, default=512)
    parser.add_argument('--n_heads', type=int, default=8)
    parser.add_argument('--e_layers', type=int, default=2)
    parser.add_argument('--d_layers', type=int, default=1)
    parser.add_argument('--d_ff', type=int, default=2048)
    parser.add_argument('--moving_avg', type=int, default=25)
    parser.add_argument('--factor', type=int, default=1)
    parser.add_argument('--distil', action='store_false', default=True)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--embed', type=str, default='timeF')
    parser.add_argument('--activation', type=str, default='gelu')
    parser.add_argument('--channel_independence', type=int, default=1)
    parser.add_argument('--decomp_method', type=str, default='moving_avg')
    parser.add_argument('--use_norm', type=int, default=1)
    parser.add_argument('--down_sampling_layers', type=int, default=0)
    parser.add_argument('--down_sampling_window', type=int, default=1)
    parser.add_argument('--down_sampling_method', type=str, default=None)
    parser.add_argument('--seg_len', type=int, default=96)
    parser.add_argument('--num_workers', type=int, default=10)
    parser.add_argument('--itr', type=int, default=1)
    parser.add_argument('--train_epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--learning_rate', type=float, default=0.0001)
    parser.add_argument('--des', type=str, default='test')
    parser.add_argument('--loss', type=str, default='MSE')
    parser.add_argument('--lradj', type=str, default='type1')
    parser.add_argument('--use_amp', action='store_true', default=False)
    parser.add_argument('--use_gpu', action='store_true', default=True)
    parser.add_argument('--no_use_gpu', action='store_false', dest='use_gpu')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--gpu_type', type=str, default='cuda')
    parser.add_argument('--use_multi_gpu', action='store_true', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3')
    parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[128, 128])
    parser.add_argument('--p_hidden_layers', type=int, default=2)
    parser.add_argument('--use_dtw', action='store_true', default=False)
    parser.add_argument('--augmentation_ratio', type=int, default=0)
    parser.add_argument('--seed', type=int, default=2)
    parser.add_argument('--jitter', default=False, action='store_true')
    parser.add_argument('--scaling', default=False, action='store_true')
    parser.add_argument('--permutation', default=False, action='store_true')
    parser.add_argument('--randompermutation', default=False, action='store_true')
    parser.add_argument('--magwarp', default=False, action='store_true')
    parser.add_argument('--timewarp', default=False, action='store_true')
    parser.add_argument('--windowslice', default=False, action='store_true')
    parser.add_argument('--windowwarp', default=False, action='store_true')
    parser.add_argument('--rotation', default=False, action='store_true')
    parser.add_argument('--spawner', default=False, action='store_true')
    parser.add_argument('--dtwwarp', default=False, action='store_true')
    parser.add_argument('--shapedtwwarp', default=False, action='store_true')
    parser.add_argument('--wdba', default=False, action='store_true')
    parser.add_argument('--discdtw', default=False, action='store_true')
    parser.add_argument('--discsdtw', default=False, action='store_true')
    parser.add_argument('--extra_tag', type=str, default='')
    parser.add_argument('--patch_len', type=int, default=16)
    parser.add_argument('--node_dim', type=int, default=10)
    parser.add_argument('--gcn_depth', type=int, default=2)
    parser.add_argument('--gcn_dropout', type=float, default=0.3)
    parser.add_argument('--propalpha', type=float, default=0.3)
    parser.add_argument('--conv_channel', type=int, default=32)
    parser.add_argument('--skip_channel', type=int, default=32)
    parser.add_argument('--individual', action='store_true', default=False)
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--top_p', type=float, default=0.5)
    parser.add_argument('--pos', type=int, default=1)
    return parser


def run_production_experiment(model_name, dataset_name, predict_date, cpu=False):
    fix_seed = 2021
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)

    from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast

    parser = _build_run_parser()
    args = parser.parse_args([])

    ds = DATASETS_CONFIG[dataset_name]
    mc = MODEL_CONFIGS[model_name]

    for k, v in COMMON_ARGS.items():
        setattr(args, k, v)
    for k, v in ds.items():
        setattr(args, k, v)
    for k, v in mc.items():
        setattr(args, k, v)

    args.model = model_name
    args.des = f"{dataset_name}_{model_name}"
    args.model_id = f"{dataset_name}_{COMMON_ARGS['seq_len']}_{ds['pred_len']}"
    args.production = True
    args.predict_date = predict_date
    args.inverse = True
    if cpu:
        args.use_gpu = False

    if torch.cuda.is_available() and args.use_gpu:
        args.device = torch.device(f'cuda:{args.gpu}')
    else:
        args.device = torch.device('cpu')

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    exp = Exp_Long_Term_Forecast(args)
    setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_dt{}_{}_{}'.format(
        args.task_name, args.model_id, args.model, args.data,
        args.features, args.seq_len, args.label_len, args.pred_len,
        args.d_model, args.n_heads, args.e_layers, args.d_layers,
        args.d_ff, args.expand, args.d_conv, args.factor, args.embed,
        args.distil, args.des, 0)

    return exp.production_predict(setting, predict_date=predict_date, save_files=False)
