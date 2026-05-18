
import copy
import glob
import os

import numpy as np
import scipy.io as sio
import scipy.sparse as sp

try:
    import h5py
except Exception:
    h5py = None


DATASET_ALIASES = {
    "1": "LandUse_21",
    "2": "CUB",
    "3": "HW",
    "4": "Multi-Fashion",
    "5": "Synthetic3d",
    "landuse_21": "LandUse_21",
    "landuse-21": "LandUse_21",
    "cub": "CUB",
    "hw": "HW",
    "fashion": "Multi-Fashion",
    "multi-fashion": "Multi-Fashion",
    "multi_fashion": "Multi-Fashion",
    "synthetic3d": "Synthetic3d",
    "synthetic_3d": "Synthetic3d",
    "scene15": "Scene15",
    "scene-15": "Scene15",
    "scene_15": "Scene15",
    "bdgp": "BDGP",
    "bdgp-": "BDGP",
    "reuters": "Reuters",
    "tinyimage": "TinyImage",
    "tiny-image": "TinyImage",
    "tiny_image": "TinyImage",
}


KNOWN_DATASET_INFO = {
    "HW": {
        "filename": "HW.mat",
        "fallback_filenames": ["HW.mat", "hw.mat"],
        "view_ids": [1, 4],
        "normalize": "minmax",
    },
    "Synthetic3d": {
        "filename": "synthetic3d.mat",
        "fallback_filenames": ["synthetic3d.mat", "Synthetic3d.mat"],
        "view_ids": [0, 1],
        "normalize": "minmax",
    },
    "Scene15": {
        "filename": "Scene15.mat",
        "fallback_filenames": ["Scene15.mat", "scene15.mat", "Scene-15.mat", "Scene_15.mat"],
        "view_ids": None,
        "normalize": "minmax",
    },
    "Reuters": {
        "filename": "Reuters.mat",
        "fallback_filenames": ["Reuters.mat", "reuters.mat"],
        "view_ids": [3, 4],  # use the two smallest views to reduce memory pressure
        "normalize": "l2",
    },
    "TinyImage": {
        "filename": "tinyimage.mat",
        "fallback_filenames": ["tinyimage.mat", "TinyImage.mat", "tinyImage.mat"],
        "view_ids": [0, 1],
        "normalize": "minmax",
    },
}


KNOWN_BASE_CONFIGS = {
    "HW": dict(
        Autoencoder=dict(
            arch1=[76, 1024, 1024, 1024, 128],
            arch2=[64, 1024, 1024, 1024, 128],
            activations1="relu",
            activations2="relu",
            batchnorm=True,
        ),
        training=dict(
            seed=1,
            run_seeds=[1, 2, 3],
            mask_seed=5,
            missing_rate=0.3,
            batch_size=256,
            epoch=200,
            lr=1.0e-4,
            weight_decay=1.0e-5,
            lambda1=1.0,
            lambda2=0.1,
            n_clusters=10,
        ),
        consistency=dict(
            lambda_cons=0.01,
            lambda_clu=0.01,
            nac_inner_weight=1.0,
            pc_inner_weight=0.5,
            view_align_inner_weight=0.5,
            cdm_inner_weight=1.0,
            fusion_recon_inner_weight=0.3,
            hc_inner_weight=0.5,
            pc_entropy_weight=0.02,
            proto_temperature=0.50,
            neighbor_metric="cosine",
            impute_blend=0.85,
            warmup_ratio=0.20,
        ),
        evaluation=dict(
            use_kmeans=True,
            kmeans_n_init=50,
            normalize_before_kmeans=True,
        ),
        diffusion=dict(
            emb_size=128,
            time_type="sinusoidal",
            out_dim1=128,
            out_dim2=128,
        ),
        noise_scheduler=dict(
            num_timesteps=200,
            beta_schedule="linear",
        ),
    ),
}


LABEL_KEYS = ["Y", "y", "gt", "GT", "label", "labels", "Label", "truelabel", "truth", "gnd", "target"]
VIEW_KEYS = ["X", "x", "data", "Data", "views", "Views", "fea", "Fea"]


def normalize_dataset_name(data_name):
    if data_name is None:
        raise ValueError("data_name cannot be None")
    key = str(data_name).strip()
    if key == "":
        raise ValueError("data_name cannot be empty")
    return DATASET_ALIASES.get(key, DATASET_ALIASES.get(key.lower(), key))


def _unique_keep_order(items):
    out = []
    seen = set()
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _candidate_filenames(data_name):
    info = KNOWN_DATASET_INFO.get(data_name, {})
    names = []
    if "filename" in info:
        names.append(info["filename"])
    names.extend(info.get("fallback_filenames", []))

    raw = data_name.strip()
    variants = {
        raw,
        raw.lower(),
        raw.upper(),
        raw.replace("-", "_"),
        raw.replace("_", "-"),
        raw.replace("-", ""),
        raw.replace("_", ""),
    }
    for item in list(variants):
        variants.add(item.lower())
        variants.add(item.upper())

    for item in variants:
        if not item.endswith(".mat"):
            names.append(f"{item}.mat")
        else:
            names.append(item)

    return _unique_keep_order(names)


def _find_dataset_file(data_name, data_root):
    data_root = os.path.abspath(data_root)
    if os.path.isfile(data_root) and data_root.lower().endswith(".mat"):
        return data_root

    candidate_names = _candidate_filenames(data_name)

    for name in candidate_names:
        direct = os.path.join(data_root, name)
        if os.path.isfile(direct):
            return direct

    exact_matches = []
    for name in candidate_names:
        exact_matches.extend(glob.glob(os.path.join(data_root, "**", name), recursive=True))
    if exact_matches:
        return sorted(exact_matches)[0]

    loose_matches = []
    name_key = data_name.lower().replace("-", "").replace("_", "")
    for path in glob.glob(os.path.join(data_root, "**", "*.mat"), recursive=True):
        file_key = os.path.splitext(os.path.basename(path))[0].lower().replace("-", "").replace("_", "")
        if name_key and name_key in file_key:
            loose_matches.append(path)
    if loose_matches:
        return sorted(loose_matches)[0]

    only_mats = glob.glob(os.path.join(data_root, "*.mat"))
    if len(only_mats) == 1:
        return only_mats[0]

    raise FileNotFoundError(
        f"Cannot find a .mat file for dataset '{data_name}' under '{data_root}'."
    )


def _safe_squeeze(x):
    if isinstance(x, np.ndarray):
        return np.squeeze(x)
    return x


def _decode_if_bytes(x):
    if isinstance(x, bytes):
        try:
            return x.decode("utf-8")
        except Exception:
            try:
                return x.decode("latin1")
            except Exception:
                return x
    return x


def _decode_matlab_attr(value):
    if isinstance(value, np.ndarray) and value.shape == ():
        value = value.item()
    return _decode_if_bytes(value)


def _as_object_array(items, shape=None):
    if shape is None:
        arr = np.empty((len(items),), dtype=object)
        for i, item in enumerate(items):
            arr[i] = item
        return arr

    arr = np.empty(shape, dtype=object)
    flat = arr.reshape(-1)
    for i, item in enumerate(items):
        flat[i] = item
    return arr


def _transpose_like_matlab(arr):
    arr = np.array(arr)
    if arr.ndim >= 2:
        arr = arr.T
    return arr


def _try_decode_char_dataset(dataset, data):
    matlab_class = _decode_matlab_attr(dataset.attrs.get("MATLAB_class", None))
    if matlab_class != "char":
        return None

    arr = np.array(data)
    arr = _transpose_like_matlab(arr)
    arr = np.squeeze(arr)

    try:
        if arr.dtype.kind in {"u", "i"}:
            flat = arr.reshape(-1).tolist()
            return "".join(chr(int(v)) for v in flat if int(v) != 0)
        if arr.dtype.kind in {"S", "U"}:
            flat = arr.reshape(-1).tolist()
            return "".join(_decode_if_bytes(v) for v in flat)
    except Exception:
        pass

    return arr


def _read_h5_item(item, root):
    if h5py is None:
        raise ImportError("h5py is required to read MATLAB v7.3 files.")

    if isinstance(item, h5py.Group):
        return {k: _read_h5_item(item[k], root) for k in item.keys()}

    if isinstance(item, h5py.Dataset):
        ref_type = h5py.check_dtype(ref=item.dtype)

        if ref_type is not None:
            refs = np.array(item[()])
            values = []
            for ref in refs.reshape(-1):
                try:
                    if ref:
                        values.append(_read_h5_item(root[ref], root))
                    else:
                        values.append(None)
                except Exception:
                    values.append(None)

            if refs.ndim >= 2:
                target_shape = refs.T.shape
            else:
                target_shape = refs.shape

            return _as_object_array(values, shape=target_shape)

        data = item[()]

        decoded_char = _try_decode_char_dataset(item, data)
        if decoded_char is not None:
            return decoded_char

        if item.dtype.kind in {"S", "U"}:
            arr = np.array(data)
            arr = _transpose_like_matlab(arr)
            return _safe_squeeze(arr)

        arr = np.array(data)
        arr = _transpose_like_matlab(arr)
        arr = _safe_squeeze(arr)

        if isinstance(arr, np.ndarray) and arr.shape == ():
            try:
                return arr.item()
            except Exception:
                return arr

        return arr

    return np.array(item)


def _load_mat_file(mat_path):
    try:
        data = sio.loadmat(mat_path)
        return {k: v for k, v in data.items() if not k.startswith("__")}
    except NotImplementedError:
        if h5py is None:
            raise
    except ValueError:
        if h5py is None:
            raise
    except Exception:
        if h5py is None:
            raise

    with h5py.File(mat_path, "r") as f:
        return {k: _read_h5_item(f[k], f) for k in f.keys()}


def _unwrap_singleton_object(obj):
    while isinstance(obj, np.ndarray) and obj.dtype == object and obj.size == 1:
        obj = obj.reshape(-1)[0]
    return obj


def _is_sparse(obj):
    return sp.issparse(obj)


def _to_dense_if_sparse(obj):
    if _is_sparse(obj):
        return obj.toarray()
    return obj


def _flatten_object_items(obj):
    obj = _unwrap_singleton_object(obj)

    if isinstance(obj, dict):
        for value in obj.values():
            yield from _flatten_object_items(value)
        return

    if isinstance(obj, np.ndarray) and obj.dtype == object:
        for item in obj.reshape(-1):
            yield from _flatten_object_items(item)
        return

    if isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _flatten_object_items(item)
        return

    yield obj


def _to_numpy_numeric(obj):
    obj = _unwrap_singleton_object(obj)

    if _is_sparse(obj):
        return obj

    if isinstance(obj, np.ndarray) and obj.dtype != object:
        return np.array(obj)

    if isinstance(obj, (list, tuple)):
        try:
            arr = np.array(obj)
            if arr.dtype != object:
                return arr
        except Exception:
            pass

    return None


def _collect_numeric_arrays(obj, out_list):
    for item in _flatten_object_items(obj):
        arr = _to_numpy_numeric(item)
        if arr is not None:
            out_list.append(arr)


def _normalize_labels(arr):
    arr = _to_dense_if_sparse(arr)
    arr = np.asarray(arr).squeeze()

    if arr.ndim > 1:
        if 1 in arr.shape:
            arr = arr.reshape(-1)
        else:
            return None

    try:
        arr = arr.astype(np.int64)
    except Exception:
        try:
            arr = np.asarray(arr, dtype=np.float64).astype(np.int64)
        except Exception:
            return None

    if arr.size == 0:
        return None

    return arr.reshape(-1)


def _looks_like_labels(arr):
    labels = _normalize_labels(arr)
    if labels is None or labels.size < 2:
        return False

    unique_count = np.unique(labels).size
    upper = max(1000, int(np.sqrt(labels.size)) * 4)
    return 2 <= unique_count <= min(labels.size, upper)


def _find_labels_in_object(obj):
    for item in _flatten_object_items(obj):
        labels = _normalize_labels(item)
        if labels is not None and _looks_like_labels(labels):
            return labels
    return None


def _find_labels(mat_dict):
    for key in LABEL_KEYS:
        if key in mat_dict:
            labels = _find_labels_in_object(mat_dict[key])
            if labels is not None:
                return labels, key

    for key, value in mat_dict.items():
        if key.startswith("__"):
            continue
        labels = _find_labels_in_object(value)
        if labels is not None:
            return labels, key

    return None, None


def _shape_of(arr):
    if _is_sparse(arr):
        return tuple(arr.shape)
    return tuple(np.asarray(arr).shape)


def _infer_n_samples(candidate_arrays, labels=None):
    if labels is not None:
        return int(np.asarray(labels).reshape(-1).shape[0])

    freq = {}
    for arr in candidate_arrays:
        shape = _shape_of(arr)
        if len(shape) == 0:
            continue
        if len(shape) == 1:
            dim = int(shape[0])
            freq[dim] = freq.get(dim, 0) + 1
            continue
        for dim in shape[:2]:
            dim = int(dim)
            freq[dim] = freq.get(dim, 0) + 1

    if not freq:
        return None

    best_dim = sorted(freq.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)[0][0]
    return int(best_dim)


def _normalize_view(arr, n_samples=None):
    if _is_sparse(arr):
        view = arr
        if n_samples is not None:
            if view.shape[0] != n_samples and view.shape[1] == n_samples:
                view = view.T
            elif view.shape[0] != n_samples and view.shape[1] != n_samples:
                return None
        try:
            view = view.astype(np.float32).tocsr()
        except Exception:
            return None
        if min(view.shape) <= 0:
            return None
        return view

    arr = np.asarray(arr)
    arr = np.squeeze(arr)

    if arr.size == 0:
        return None

    if arr.ndim == 0:
        return None

    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)

    if arr.ndim > 2:
        if n_samples is not None and n_samples in arr.shape:
            axis = list(arr.shape).index(n_samples)
            arr = np.moveaxis(arr, axis, 0)
            arr = arr.reshape(arr.shape[0], -1)
        else:
            arr = arr.reshape(arr.shape[0], -1)

    if n_samples is not None:
        if arr.shape[0] != n_samples and arr.shape[1] == n_samples:
            arr = arr.T
        elif arr.shape[0] != n_samples and arr.shape[1] != n_samples:
            return None

    try:
        arr = arr.astype(np.float32)
    except Exception:
        return None

    if arr.ndim != 2 or min(arr.shape) <= 0:
        return None

    return arr


def _view_signature(view):
    shape = tuple(view.shape)
    if _is_sparse(view):
        sample = view[: min(3, shape[0]), : min(3, shape[1])].toarray()
    else:
        sample = np.asarray(view[: min(3, shape[0]), : min(3, shape[1])])
    return shape + (float(np.sum(sample)),)


def _extract_views(mat_dict, n_samples=None, view_ids=None):
    candidate_arrays = []

    for key in VIEW_KEYS:
        if key in mat_dict:
            _collect_numeric_arrays(mat_dict[key], candidate_arrays)

    if len(candidate_arrays) < 2:
        for key, value in mat_dict.items():
            if key in LABEL_KEYS or key.lower() in {item.lower() for item in LABEL_KEYS}:
                continue
            _collect_numeric_arrays(value, candidate_arrays)

    if n_samples is None:
        n_samples = _infer_n_samples(candidate_arrays)

    normalized_views = []
    seen = set()
    for arr in candidate_arrays:
        view = _normalize_view(arr, n_samples=n_samples)
        if view is None:
            continue
        dense_for_check = view.toarray() if _is_sparse(view) and max(view.shape) <= 2048 else None
        if dense_for_check is not None and _looks_like_labels(dense_for_check):
            continue

        signature = _view_signature(view)
        if signature in seen:
            continue
        seen.add(signature)
        normalized_views.append(view)

    if view_ids is not None and len(normalized_views) > max(view_ids):
        selected = []
        for idx in view_ids:
            view = normalized_views[idx]
            if view is not None:
                selected.append(view)
        normalized_views = selected

    if len(normalized_views) < 2:
        raise ValueError(
            "Failed to infer at least two views from the dataset file. "
            "Please check the .mat structure."
        )

    return normalized_views


def _next_power_of_two(value):
    value = int(max(1, value))
    return 1 << (value - 1).bit_length()


def _make_arch(input_dim, latent_dim=128):
    hidden_dim = _next_power_of_two(max(latent_dim * 2, min(1024, max(256, input_dim))))
    hidden_dim = min(max(hidden_dim, 256), 1024)
    return [int(input_dim), int(hidden_dim), int(hidden_dim), int(hidden_dim), int(latent_dim)]


def _choose_batch_size(n_samples):
    if n_samples is None:
        return 256
    if n_samples < 512:
        return 64
    if n_samples < 5000:
        return 128
    return 256


def _build_generic_base_config(view_dims, n_clusters, n_samples=None):
    latent_dim = 128
    return dict(
        Autoencoder=dict(
            arch1=_make_arch(view_dims[0], latent_dim=latent_dim),
            arch2=_make_arch(view_dims[1], latent_dim=latent_dim),
            activations1="relu",
            activations2="relu",
            batchnorm=True,
        ),
        training=dict(
            seed=1,
            run_seeds=[1, 2, 3],
            mask_seed=5,
            missing_rate=0.3,
            batch_size=_choose_batch_size(n_samples),
            epoch=200,
            lr=1.0e-4,
            weight_decay=1.0e-5,
            lambda1=1.0,
            lambda2=0.1,
            n_clusters=int(n_clusters),
        ),
        consistency=dict(
            lambda_cons=1,
            lambda_clu=0.01,
            nac_inner_weight=0.01,
            pc_inner_weight=0.5,
            view_align_inner_weight=0.5,
            cdm_inner_weight=1.0,
            fusion_recon_inner_weight=0.3,
            hc_inner_weight=0.5,
            pc_entropy_weight=0.02,
            proto_temperature=0.50,
            neighbor_metric="cosine",
            impute_blend=0.85,
            warmup_ratio=0.20,
        ),
        evaluation=dict(
            use_kmeans=True,
            kmeans_n_init=50,
            normalize_before_kmeans=True,
        ),
        diffusion=dict(
            emb_size=latent_dim,
            time_type="sinusoidal",
            out_dim1=latent_dim,
            out_dim2=latent_dim,
        ),
        noise_scheduler=dict(
            num_timesteps=100,
            beta_schedule="linear",
        ),
    )


def get_dataset_info(data_name, data_root="data"):
    data_name = normalize_dataset_name(data_name)
    info = copy.deepcopy(KNOWN_DATASET_INFO.get(data_name, {}))
    mat_path = _find_dataset_file(data_name, data_root)

    info.setdefault("view_ids", None)
    info.setdefault("normalize", "minmax")
    info["name"] = data_name
    info["root"] = data_root
    info["mat_path"] = mat_path
    info["filename"] = os.path.basename(mat_path)
    info["fallback_filenames"] = _candidate_filenames(data_name)
    return info


def infer_dataset_meta(data_name, data_root="data"):
    data_name = normalize_dataset_name(data_name)
    data_info = get_dataset_info(data_name, data_root=data_root)
    mat_dict = _load_mat_file(data_info["mat_path"])

    labels, label_key = _find_labels(mat_dict)

    candidate_arrays = []
    for key in VIEW_KEYS:
        if key in mat_dict:
            _collect_numeric_arrays(mat_dict[key], candidate_arrays)
    if len(candidate_arrays) < 2:
        for key, value in mat_dict.items():
            if key in LABEL_KEYS or key.lower() in {item.lower() for item in LABEL_KEYS}:
                continue
            _collect_numeric_arrays(value, candidate_arrays)

    n_samples = _infer_n_samples(candidate_arrays, labels=labels)
    views = _extract_views(
        mat_dict=mat_dict,
        n_samples=n_samples,
        view_ids=data_info.get("view_ids"),
    )

    if n_samples is None:
        n_samples = int(views[0].shape[0])

    view_dims = [int(view.shape[1]) for view in views[:2]]

    if labels is None:
        raise ValueError(
            f"Cannot infer n_clusters because no label vector was found in '{data_info['mat_path']}'."
        )

    n_clusters = int(np.unique(labels).size)

    return dict(
        data_name=data_name,
        mat_path=data_info["mat_path"],
        label_key=label_key,
        n_samples=n_samples,
        n_clusters=n_clusters,
        n_views_detected=len(views),
        view_dims=view_dims,
    )


def get_default_config(data_name, data_root="data", missing_rate=None):
    data_name = normalize_dataset_name(data_name)
    meta = infer_dataset_meta(data_name, data_root=data_root)

    if data_name in KNOWN_BASE_CONFIGS:
        config = copy.deepcopy(KNOWN_BASE_CONFIGS[data_name])
    else:
        config = _build_generic_base_config(
            view_dims=meta["view_dims"],
            n_clusters=meta["n_clusters"],
            n_samples=meta["n_samples"],
        )

    config = finalize_config(
        config=config,
        view_dims=meta["view_dims"],
        n_clusters=meta["n_clusters"],
        missing_rate=missing_rate,
    )

    config["data"] = get_dataset_info(data_name, data_root=data_root)
    config["data"]["label_key"] = meta["label_key"]
    config["data"]["n_samples"] = meta["n_samples"]
    config["data"]["n_views_detected"] = meta["n_views_detected"]
    config["data"]["view_dims"] = meta["view_dims"]

    config["dataset"] = data_name
    config.setdefault("print_num", 1)

    if missing_rate is not None:
        config["training"]["missing_rate"] = float(missing_rate)

    return config


def finalize_config(config, view_dims, n_clusters, missing_rate=None):
    config = copy.deepcopy(config)

    if len(view_dims) != 2:
        raise ValueError(f"This model is dual-view only, but got view_dims={view_dims}")

    config["Autoencoder"]["arch1"][0] = int(view_dims[0])
    config["Autoencoder"]["arch2"][0] = int(view_dims[1])
    config["training"]["n_clusters"] = int(n_clusters)

    if missing_rate is not None:
        config["training"]["missing_rate"] = float(missing_rate)

    latent_dim = int(config["Autoencoder"]["arch1"][-1])
    config["diffusion"]["out_dim1"] = latent_dim
    config["diffusion"]["out_dim2"] = latent_dim
    config["diffusion"]["emb_size"] = latent_dim

    return config


def build_config(data_name, view_dims=None, n_clusters=None, missing_rate=None, data_root="data"):
    if view_dims is None or n_clusters is None:
        return get_default_config(data_name, data_root=data_root, missing_rate=missing_rate)

    config = get_default_config(data_name, data_root=data_root, missing_rate=missing_rate)
    config = finalize_config(
        config=config,
        view_dims=view_dims,
        n_clusters=n_clusters,
        missing_rate=missing_rate,
    )
    return config


def _dense_float32(view):
    if _is_sparse(view):
        return view.toarray().astype(np.float32, copy=False)
    return np.asarray(view, dtype=np.float32)


def _minmax_normalize_dense(x):
    x = np.asarray(x, dtype=np.float32)
    x_min = x.min(axis=0, keepdims=True)
    x_max = x.max(axis=0, keepdims=True)
    denom = x_max - x_min
    denom[denom < 1e-8] = 1.0
    return (x - x_min) / denom


def _zscore_normalize_dense(x):
    x = np.asarray(x, dtype=np.float32)
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    return (x - mean) / std


def _l2_normalize_rows_dense(x):
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms < 1e-8] = 1.0
    return x / norms


def normalize_views_dense(views, mode="minmax"):
    mode = str(mode or "none").lower()
    normalized = []
    for view in views:
        x = _dense_float32(view)
        if mode in {"none", "raw"}:
            normalized.append(x)
        elif mode in {"minmax", "min-max"}:
            normalized.append(_minmax_normalize_dense(x))
        elif mode in {"zscore", "standard", "standardize"}:
            normalized.append(_zscore_normalize_dense(x))
        elif mode in {"l2", "l2row", "row-l2"}:
            normalized.append(_l2_normalize_rows_dense(x))
        else:
            raise ValueError(f"Unsupported normalize mode: {mode}")
    return normalized


def generate_missing_mask(n_samples, view_num, missrate, seed=42):
    missrate = float(missrate)
    if not 0.0 <= missrate <= 1.0:
        raise ValueError(f"missrate must be in [0, 1], but got {missrate}")

    rng = np.random.RandomState(seed)
    observe_prob = 1.0 - missrate
    mask = (rng.rand(int(n_samples), int(view_num)) < observe_prob).astype(np.int64)

    for i in range(mask.shape[0]):
        if mask[i].sum() == 0:
            mask[i, rng.randint(mask.shape[1])] = 1

    return mask


def load_dual_view_data_bundle(data_name_or_config, missrate=None, data_root="data", normalize=None, shuffle=False, seed=42):
    if isinstance(data_name_or_config, dict):
        config = data_name_or_config
        data_name = config.get("dataset", config.get("data", {}).get("name"))
        if data_name is None:
            raise ValueError("config does not contain dataset name")
        data_root = config.get("data", {}).get("root", data_root)
        if missrate is None:
            missrate = config.get("training", {}).get("missing_rate", 0.0)
        if normalize is None:
            normalize = config.get("data", {}).get("normalize", "minmax")
    else:
        data_name = data_name_or_config

    data_name = normalize_dataset_name(data_name)
    data_info = get_dataset_info(data_name, data_root=data_root)
    mat_dict = _load_mat_file(data_info["mat_path"])
    labels, label_key = _find_labels(mat_dict)

    if labels is None:
        raise ValueError(f"Failed to find labels in '{data_info['mat_path']}'.")

    n_samples = int(labels.shape[0])
    views = _extract_views(
        mat_dict=mat_dict,
        n_samples=n_samples,
        view_ids=data_info.get("view_ids"),
    )
    views = views[:2]

    normalize_mode = normalize if normalize is not None else data_info.get("normalize", "minmax")
    X = normalize_views_dense(views, mode=normalize_mode)

    Y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if Y.min() == 1:
        Y = Y - 1

    mask = generate_missing_mask(n_samples=len(Y), view_num=2, missrate=missrate or 0.0, seed=seed)
    X_masked = [x * mask[:, i:i + 1].astype(np.float32) for i, x in enumerate(X)]

    if shuffle:
        rng = np.random.RandomState(seed + 123)
        perm = rng.permutation(len(Y))
        X = [x[perm] for x in X]
        X_masked = [x[perm] for x in X_masked]
        mask = mask[perm]
        Y = Y[perm]

    return dict(
        X=X,
        X_masked=X_masked,
        Y=Y,
        mask=mask,
        view_num=2,
        view_dims=[int(X[0].shape[1]), int(X[1].shape[1])],
        cluster_num=int(np.unique(Y).size),
        data_name=data_name,
        mat_path=data_info["mat_path"],
        label_key=label_key,
        normalize=normalize_mode,
    )
