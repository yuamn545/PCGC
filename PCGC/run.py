import argparse
import itertools
import os
import random
import gc
import traceback

import numpy as np
import torch
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
    precision_score,
    recall_score,
)

from configure import (
    get_default_config,
    normalize_dataset_name,
    load_dual_view_data_bundle,
)

try:
    from datasets import load_data as external_load_data
except Exception:
    external_load_data = None

from PCGC import pcgc


TRUE_SET = {'1', 'true', 'yes', 'y', 'on'}
FALSE_SET = {'0', 'false', 'no', 'n', 'off'}
DEFAULT_DATASETS = 'synthetic3d'
DEFAULT_MISSING_RATES = '0.1'


def parse_args():
    parser = argparse.ArgumentParser()

    # Modify these defaults directly, then click the IDE run button.
    parser.add_argument(
        '--dataset',
        type=str,
        default=DEFAULT_DATASETS,
        help='single dataset name or comma-separated dataset names',
    )
    parser.add_argument(
        '--missing_rate',
        type=str,
        default=DEFAULT_MISSING_RATES,
        help='single value or comma-separated values',
    )
    parser.add_argument('--seeds', type=str, default='1,2', help='comma-separated random seeds')
    parser.add_argument('--devices', type=str, default='0', help='gpu device ids')
    parser.add_argument('--data_root', type=str, default='data', help='dataset root directory or full .mat path')
    parser.add_argument(
        '--reuse_data_bundle',
        type=str,
        default='1',
        help='reuse the same constructed missing-data bundle across different seeds at the same missing rate',
    )
    parser.add_argument(
        '--continue_on_error',
        type=str,
        default='1',
        help='continue to the next dataset or missing rate when one experiment fails',
    )

    return parser.parse_args()


def parse_dataset_names(dataset_arg):
    datasets = []
    for item in str(dataset_arg).split(','):
        item = item.strip()
        if not item:
            continue
        datasets.append(normalize_dataset_name(item))
    if not datasets:
        raise ValueError('dataset list is empty')
    return datasets


def parse_missing_rates(missing_rate_arg):
    rates = []
    for item in str(missing_rate_arg).split(','):
        item = item.strip()
        if not item:
            continue
        value = float(item)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f'missing_rate must be in [0, 1], but got {value}')
        rates.append(value)
    if not rates:
        raise ValueError('missing_rate is empty')
    return rates


def parse_seeds(seeds_arg):
    seeds = []
    for item in str(seeds_arg).split(','):
        item = item.strip()
        if not item:
            continue
        seeds.append(int(item))
    if not seeds:
        raise ValueError('seeds is empty')
    return seeds


def parse_bool_arg(value):
    text = str(value).strip().lower()
    if text in TRUE_SET:
        return True
    if text in FALSE_SET:
        return False
    raise ValueError(f'Unsupported boolean value: {value}')


def set_random_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def cluster_acc(y_true, y_pred):
    y_true = np.asarray(y_true).astype(np.int64)
    y_pred = np.asarray(y_pred).astype(np.int64)

    d = int(max(y_pred.max(), y_true.max()) + 1)
    w = np.zeros((d, d), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1

    row_ind, col_ind = linear_sum_assignment(w.max() - w)
    return float(sum(w[i, j] for i, j in zip(row_ind, col_ind)) / y_pred.size)


def best_map(y_true, y_pred):
    y_true = np.asarray(y_true).astype(np.int64)
    y_pred = np.asarray(y_pred).astype(np.int64)

    d = int(max(y_pred.max(), y_true.max()) + 1)
    w = np.zeros((d, d), dtype=np.int64)
    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1

    row_ind, col_ind = linear_sum_assignment(w.max() - w)
    mapping = {row: col for row, col in zip(row_ind, col_ind)}
    return np.vectorize(lambda x: mapping.get(x, x))(y_pred).astype(np.int64)


def purity_score(y_true, y_pred):
    y_true = np.asarray(y_true).astype(np.int64)
    y_pred = np.asarray(y_pred).astype(np.int64)

    labels_pred = np.unique(y_pred)
    total = 0
    for c in labels_pred:
        idx = np.where(y_pred == c)[0]
        if idx.size == 0:
            continue
        true_labels = y_true[idx]
        counts = np.bincount(true_labels)
        total += counts.max()
    return float(total / len(y_true))


def _to_float(value):
    try:
        if value is None:
            return np.nan
        return float(value)
    except Exception:
        return np.nan


def parse_train_output(train_output, y_true):
    metrics = {
        'acc': np.nan,
        'nmi': np.nan,
        'purity': np.nan,
        'fscore': np.nan,
        'ari': np.nan,
        'recall': np.nan,
        'precision': np.nan,
        'y_pred': None,
        'train_time_s': np.nan,
    }

    if isinstance(train_output, dict):
        lower = {str(k).lower(): v for k, v in train_output.items()}
        metrics['acc'] = _to_float(lower.get('acc', lower.get('accuracy')))
        metrics['nmi'] = _to_float(lower.get('nmi'))
        metrics['purity'] = _to_float(lower.get('purity', lower.get('pur')))
        metrics['fscore'] = _to_float(lower.get('fscore', lower.get('f1')))
        metrics['ari'] = _to_float(lower.get('ari'))
        metrics['recall'] = _to_float(lower.get('recall'))
        metrics['precision'] = _to_float(lower.get('precision'))
        metrics['y_pred'] = lower.get('y_pred', lower.get('pred', lower.get('labels')))
        metrics['train_time_s'] = _to_float(
            lower.get('train_time_s', lower.get('time', lower.get('time_s')))
        )

    elif isinstance(train_output, (tuple, list)):
        if len(train_output) >= 3:
            metrics['acc'] = _to_float(train_output[0])
            metrics['nmi'] = _to_float(train_output[1])
            metrics['ari'] = _to_float(train_output[2])

        if len(train_output) >= 4:
            fourth = train_output[3]
            metrics['fscore'] = _to_float(fourth) if np.isscalar(fourth) else np.nan
            metrics['y_pred'] = None if np.isscalar(fourth) else np.asarray(fourth)

        if len(train_output) >= 6:
            metrics['fscore'] = _to_float(train_output[3])
            metrics['recall'] = _to_float(train_output[4])
            metrics['precision'] = _to_float(train_output[5])

        if len(train_output) >= 7:
            metrics['y_pred'] = np.asarray(train_output[6])

        if len(train_output) >= 8:
            metrics['train_time_s'] = _to_float(train_output[7])

    else:
        raise TypeError(f'Unsupported train output type: {type(train_output)}')

    if metrics['y_pred'] is not None:
        y_pred = np.asarray(metrics['y_pred']).reshape(-1)
        y_true = np.asarray(y_true).reshape(-1)

        if y_pred.shape[0] == y_true.shape[0]:
            y_pred_mapped = best_map(y_true, y_pred)

            if np.isnan(metrics['acc']):
                metrics['acc'] = cluster_acc(y_true, y_pred)
            if np.isnan(metrics['nmi']):
                metrics['nmi'] = normalized_mutual_info_score(y_true, y_pred)
            if np.isnan(metrics['ari']):
                metrics['ari'] = adjusted_rand_score(y_true, y_pred)
            if np.isnan(metrics['purity']):
                metrics['purity'] = purity_score(y_true, y_pred_mapped)
            if np.isnan(metrics['fscore']):
                metrics['fscore'] = f1_score(y_true, y_pred_mapped, average='macro', zero_division=0)
            if np.isnan(metrics['recall']):
                metrics['recall'] = recall_score(y_true, y_pred_mapped, average='macro', zero_division=0)
            if np.isnan(metrics['precision']):
                metrics['precision'] = precision_score(y_true, y_pred_mapped, average='macro', zero_division=0)

    return metrics


def build_optimizer(model, lr, weight_decay=0.0):
    modules = []
    for name in ['autoencoder1', 'autoencoder2', 'df1', 'df2', 'clusterLayer', 'AttentionLayer']:
        module = getattr(model, name, None)
        if module is not None:
            modules.append(module.parameters())

    if not modules:
        raise RuntimeError('No trainable modules were found when building the optimizer.')

    return torch.optim.Adam(
        itertools.chain.from_iterable(modules),
        lr=lr,
        weight_decay=float(weight_decay),
    )


def format_missing_rate(value):
    text = f'{float(value):.4f}'.rstrip('0').rstrip('.')
    return text if '.' in text else text + '.0'


def mean_std_text(values, multiply_100=False, decimals=2):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return 'nan±nan'
    mean = arr.mean()
    std = arr.std(ddof=0)
    if multiply_100:
        mean *= 100.0
        std *= 100.0
    return f'{mean:.{decimals}f}±{std:.{decimals}f}'


def print_global_header(dataset_names, missing_rates, seeds, reuse_data_bundle):
    print('Planned datasets:', ', '.join(dataset_names))
    print('Planned missing rates:', ', '.join(format_missing_rate(x) for x in missing_rates))
    print(f'Reuse missing-data bundle across seeds: {reuse_data_bundle}')
    print(f'Random seeds: {seeds}')
    print()


def print_dataset_header(dataset_name, config):
    consistency = config.get('consistency', {})
    print('=' * 100)
    print(f'Dataset: {dataset_name}')
    print(
        f"lambda_cons={consistency.get('lambda_cons', 'nan')}, "
        f"lambda_clu={consistency.get('lambda_clu', 'nan')}, "
        f"warmup_ratio={consistency.get('warmup_ratio', 'nan')}, "
        f"proto_temperature={consistency.get('proto_temperature', 'nan')}"
    )
    print('-' * 100)


def print_summary_table(missing_rate, all_metrics):
    print(f'η={format_missing_rate(missing_rate)}')

    metric_order = [
        ('ACC', 'acc', True),
        ('NMI', 'nmi', True),
        ('Purity', 'purity', True),
        ('F-score', 'fscore', True),
        ('Adj-RI', 'ari', True),
        ('Recall', 'recall', True),
        ('Precision', 'precision', True),
        ('Time(s)', 'train_time_s', False),
    ]

    for display_name, key, multiply_100 in metric_order:
        print(f'{display_name}\t{mean_std_text(all_metrics[key], multiply_100=multiply_100, decimals=2)}')


def _ensure_dense_float32(x):
    if sp.issparse(x):
        return x.toarray().astype(np.float32, copy=False)
    return np.asarray(x, dtype=np.float32)


def _standardize_labels(y):
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    if y.size == 0:
        return y
    unique = np.unique(y)
    if unique.min() == 1 and np.array_equal(unique, np.arange(1, len(unique) + 1)):
        return y - 1
    return y


def _bundle_looks_valid(bundle):
    if not isinstance(bundle, dict):
        return False
    if 'Y' not in bundle or 'mask' not in bundle:
        return False
    if 'X_masked' not in bundle and 'X' not in bundle:
        return False
    x_list = bundle.get('X_masked', bundle.get('X'))
    if not isinstance(x_list, (list, tuple)) or len(x_list) < 2:
        return False
    return True


def _load_runtime_bundle(dataset_name, missing_rate, data_root, normalize_mode, seed):
    need_generic_first = dataset_name in {'Reuters', 'TinyImage'}

    if not need_generic_first and external_load_data is not None:
        try:
            bundle = external_load_data(
                data_name_or_config=dataset_name,
                missrate=float(missing_rate),
                data_root=data_root,
                normalize=normalize_mode,
                shuffle=True,
                seed=seed,
            )
            if _bundle_looks_valid(bundle) and int(bundle.get('view_num', len(bundle.get('X_masked', [])))) == 2:
                bundle['Y'] = _standardize_labels(bundle['Y'])
                return bundle
            print(f'Info: external loader returned a non-dual-view bundle for {dataset_name}. Using generic loader instead.')
        except Exception as exc:
            print(f'Info: external loader failed for {dataset_name}: {exc}')
            print('Info: switching to the generic MATLAB loader.')

    bundle = load_dual_view_data_bundle(
        data_name_or_config=dataset_name,
        missrate=float(missing_rate),
        data_root=data_root,
        normalize=normalize_mode,
        shuffle=True,
        seed=seed,
    )
    bundle['Y'] = _standardize_labels(bundle['Y'])
    return bundle


def _prepare_runtime_inputs(data_bundle, device):
    if int(data_bundle['view_num']) != 2:
        raise ValueError(
            f"This model is dual-view only, but the loader returned {data_bundle['view_num']} views."
        )

    x1_train = torch.from_numpy(_ensure_dense_float32(data_bundle['X_masked'][0])).to(
        device=device,
        dtype=torch.float32,
        non_blocking=True,
    )
    x2_train = torch.from_numpy(_ensure_dense_float32(data_bundle['X_masked'][1])).to(
        device=device,
        dtype=torch.float32,
        non_blocking=True,
    )
    mask_tensor = torch.from_numpy(np.asarray(data_bundle['mask'], dtype=np.int64)).to(
        device=device,
        dtype=torch.long,
        non_blocking=True,
    )
    y_true = np.asarray(data_bundle['Y'], dtype=np.int64).reshape(-1)

    return {
        'x1_train': x1_train,
        'x2_train': x2_train,
        'mask_tensor': mask_tensor,
        'y_true': y_true,
        'cluster_num': int(data_bundle['cluster_num']),
        'view_dims': [int(v) for v in data_bundle['view_dims']],
    }


def _cleanup_after_run(model=None, optimizer=None):
    del optimizer
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_one_dataset(dataset_name, missing_rates, args, device, run_seeds, reuse_data_bundle):
    base_config = get_default_config(dataset_name, data_root=args.data_root)
    base_mask_seed = int(base_config['training'].get('mask_seed', 42))
    normalize_mode = base_config['data'].get('normalize', 'minmax')

    print_dataset_header(dataset_name, base_config)

    first_block = True
    for mr_idx, missing_rate in enumerate(missing_rates):
        all_metrics = {
            'acc': [],
            'nmi': [],
            'purity': [],
            'fscore': [],
            'ari': [],
            'recall': [],
            'precision': [],
            'train_time_s': [],
        }

        shared_runtime_inputs = None
        if reuse_data_bundle:
            shared_bundle_seed = base_mask_seed + mr_idx
            shared_bundle = _load_runtime_bundle(
                dataset_name=dataset_name,
                missing_rate=float(missing_rate),
                data_root=args.data_root,
                normalize_mode=normalize_mode,
                seed=shared_bundle_seed,
            )
            shared_runtime_inputs = _prepare_runtime_inputs(shared_bundle, device)

        for run_idx, seed in enumerate(run_seeds):
            if shared_runtime_inputs is None:
                data_bundle = _load_runtime_bundle(
                    dataset_name=dataset_name,
                    missing_rate=float(missing_rate),
                    data_root=args.data_root,
                    normalize_mode=normalize_mode,
                    seed=base_mask_seed + seed + run_idx,
                )
                runtime_inputs = _prepare_runtime_inputs(data_bundle, device)
            else:
                runtime_inputs = shared_runtime_inputs

            config = get_default_config(
                dataset_name,
                data_root=args.data_root,
                missing_rate=float(missing_rate),
            )
            config['print_num'] = 0
            config['training']['seed'] = int(seed)
            config['training']['n_clusters'] = int(runtime_inputs['cluster_num'])
            config['Autoencoder']['arch1'][0] = int(runtime_inputs['view_dims'][0])
            config['Autoencoder']['arch2'][0] = int(runtime_inputs['view_dims'][1])

            print(
                f"Running dataset={dataset_name}, missing_rate={format_missing_rate(missing_rate)}, seed={seed}"
            )

            set_random_seed(int(seed))

            model = pcgc(config)
            optimizer = build_optimizer(
                model,
                config['training']['lr'],
                config['training'].get('weight_decay', 0.0),
            )
            model.to_device(device)

            train_output = model.train(
                config,
                runtime_inputs['x1_train'],
                runtime_inputs['x2_train'],
                runtime_inputs['y_true'],
                runtime_inputs['mask_tensor'],
                optimizer,
                device,
            )
            metrics = parse_train_output(train_output, runtime_inputs['y_true'])

            for key in all_metrics:
                all_metrics[key].append(metrics[key])

            _cleanup_after_run(model=model, optimizer=optimizer)

        if shared_runtime_inputs is not None:
            del shared_runtime_inputs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if not first_block:
            print()
        print_summary_table(missing_rate, all_metrics)
        first_block = False


def main():
    args = parse_args()
    dataset_names = parse_dataset_names(args.dataset)
    missing_rates = parse_missing_rates(args.missing_rate)
    reuse_data_bundle = parse_bool_arg(args.reuse_data_bundle)
    continue_on_error = parse_bool_arg(args.continue_on_error)

    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.devices)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    first_dataset_config = get_default_config(dataset_names[0], data_root=args.data_root)
    config_seeds = first_dataset_config.get('training', {}).get('run_seeds', [1, 2, 3])
    cli_seeds = parse_seeds(args.seeds) if str(args.seeds).strip() else config_seeds
    run_seeds = cli_seeds if cli_seeds else config_seeds

    print_global_header(dataset_names, missing_rates, run_seeds, reuse_data_bundle)

    had_error = False
    for dataset_idx, dataset_name in enumerate(dataset_names):
        if dataset_idx > 0:
            print()
        try:
            run_one_dataset(
                dataset_name=dataset_name,
                missing_rates=missing_rates,
                args=args,
                device=device,
                run_seeds=run_seeds,
                reuse_data_bundle=reuse_data_bundle,
            )
        except Exception as exc:
            had_error = True
            print('=' * 100)
            print(f'Failed dataset: {dataset_name}')
            print(f'Error: {exc}')
            print(traceback.format_exc())
            if not continue_on_error:
                raise

    if had_error:
        print()
        print('Finished with some failed datasets. Please check the error logs above.')
    else:
        print()
        print('All requested datasets have finished.')


if __name__ == '__main__':
    main()
