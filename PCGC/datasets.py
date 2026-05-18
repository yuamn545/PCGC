import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import h5py
import numpy as np
import scipy.io as sio
import sklearn.preprocessing as pp

from configure import get_dataset_info, normalize_dataset_name

warnings.filterwarnings("ignore")

NORMALIZE_CLASS = {
    "minmax": pp.MinMaxScaler,
    "center": pp.StandardScaler,
    "l2": pp.Normalizer,
}

_LABEL_KEYS = [
    "Y_name",
    "truth",
    "Y",
    "gt",
    "gnd",
    "truelabel",
    "y",
    "Label",
    "label",
    "labels",
]


def _find_first_key(container, candidates):
    for key in candidates:
        if key in container:
            return key
    return None


def _is_h5_container(container):
    return isinstance(container, (h5py.File, h5py.Group))


def _read_h5_value(container, key):
    obj = container[key]
    if isinstance(obj, h5py.Dataset):
        return obj[()]
    return obj


def _materialize_obj(obj):
    if hasattr(obj, "toarray"):
        obj = obj.toarray()
    elif hasattr(obj, "A"):
        obj = obj.A
    return np.asarray(obj)


def _to_1d_label(arr):
    arr = _materialize_obj(arr)
    arr = np.squeeze(arr)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    arr = arr.astype(np.int64)
    if arr.size > 0 and np.min(arr) == 1:
        arr = arr - 1
    return arr


def _ensure_2d_view(mat, label_len):
    if hasattr(mat, "toarray"):
        mat = mat.toarray()

    mat = np.asarray(mat, dtype=np.float32)

    if mat.ndim == 1:
        if mat.size == label_len:
            mat = mat.reshape(label_len, 1)
        else:
            mat = mat.reshape(label_len, -1)

    if mat.ndim != 2:
        mat = mat.reshape(label_len, -1)

    if mat.shape[0] == label_len:
        return mat.astype(np.float32)
    if mat.shape[1] == label_len:
        return mat.T.astype(np.float32)

    if mat.shape[0] < mat.shape[1]:
        mat = mat.T

    if mat.shape[0] != label_len and mat.shape[1] == label_len:
        mat = mat.T

    return mat.astype(np.float32)


def _extract_views_from_X_names(container):
    key = _find_first_key(container, ["X_names"])
    if key is None:
        return None

    raw_names = _read_h5_value(container, key) if _is_h5_container(container) else container[key]
    raw_names = np.asarray(raw_names).reshape(-1)

    names = []
    for name in raw_names:
        if isinstance(name, (bytes, np.bytes_)):
            names.append(name.decode())
        else:
            names.append(str(name))

    views = []
    for name in names:
        if name not in container:
            continue
        obj = _read_h5_value(container, name) if _is_h5_container(container) else container[name]
        views.append(obj)

    return views if len(views) > 0 else None


def _extract_views_from_container_key(container, label_len):
    x_key = _find_first_key(container, ["X", "data", "x", "fea", "feas", "features"])
    if x_key is None:
        return None

    if _is_h5_container(container):
        Xobj = container[x_key]
        try:
            raw = np.array(Xobj[()])
        except Exception:
            raw = None

        if raw is None:
            return None

        if raw.dtype.kind in ("f", "i", "u"):
            if raw.ndim == 2 and (raw.shape[0] == label_len or raw.shape[1] == label_len):
                return [_ensure_2d_view(raw, label_len)]
            return None

        refs = raw.reshape(-1)
        views = []
        for ref in refs:
            if isinstance(ref, h5py.Reference):
                if ref == h5py.Reference():
                    continue
                data = np.array(container[ref])
            elif isinstance(ref, (bytes, str, np.bytes_)):
                name = ref.decode() if isinstance(ref, (bytes, np.bytes_)) else str(ref)
                data = np.array(container[name])
            else:
                data = np.asarray(ref)
            views.append(_ensure_2d_view(data, label_len))
        return views if len(views) > 0 else None

    Xobj = container[x_key]
    arr = np.asarray(Xobj, dtype=object)
    if arr.dtype == object:
        flat = arr.reshape(-1)
        views = []
        for item in flat:
            item_arr = np.asarray(item)
            if item_arr.ndim >= 1:
                views.append(_ensure_2d_view(item_arr, label_len))
        if len(views) > 0:
            return views

    arr = np.asarray(Xobj)
    if arr.ndim == 2 and (arr.shape[0] == label_len or arr.shape[1] == label_len):
        return [_ensure_2d_view(arr, label_len)]

    return None


def _extract_views_from_named_vars(container, label_len):
    keys = list(container.keys())
    matched = []
    for key in keys:
        if not isinstance(key, str):
            continue
        if len(key) >= 2 and key[0] in ("X", "x") and key[1:].isdigit():
            matched.append((int(key[1:]), key))

    matched.sort(key=lambda x: x[0])
    if len(matched) == 0:
        return None

    views = []
    for _, key in matched:
        obj = _read_h5_value(container, key) if _is_h5_container(container) else container[key]
        views.append(_ensure_2d_view(obj, label_len))

    return views


def _extract_views_from_numeric_candidates(container, label_len):
    exclude = {
        "__header__",
        "__version__",
        "__globals__",
        "Y_name",
        "X_names",
        "truth",
        "Y",
        "gt",
        "gnd",
        "truelabel",
        "y",
        "Label",
        "label",
        "labels",
        "X",
        "data",
        "x",
        "fea",
        "feas",
        "features",
        "view_meaning",
        "feanames",
        "class_meaning",
    }

    candidates = []
    for key in list(container.keys()):
        if not isinstance(key, str):
            continue
        if key in exclude or key.startswith("__"):
            continue

        obj = _read_h5_value(container, key) if _is_h5_container(container) else container[key]
        try:
            arr = _materialize_obj(obj)
        except Exception:
            continue

        if arr.dtype.kind not in ("f", "i", "u"):
            continue
        if arr.ndim < 2:
            continue

        arr = _ensure_2d_view(arr, label_len)
        if arr.shape[0] != label_len:
            continue
        candidates.append((key, arr))

    if len(candidates) == 0:
        return None

    candidates.sort(key=lambda x: x[0].lower())
    return [arr for _, arr in candidates]


def _read_multiview_raw(datapath: Path) -> Tuple[List[np.ndarray], np.ndarray]:
    data = None
    try:
        try:
            data = sio.loadmat(str(datapath), simplify_cells=True)
        except NotImplementedError:
            data = h5py.File(str(datapath), "r")

        y_name_key = _find_first_key(data, ["Y_name"])
        if y_name_key is not None:
            y_name = _read_h5_value(data, y_name_key) if _is_h5_container(data) else data[y_name_key]
            if isinstance(y_name, np.ndarray):
                y_name = np.asarray(y_name).reshape(-1)[0]
            if isinstance(y_name, (bytes, np.bytes_)):
                y_name = y_name.decode()
            Y = _read_h5_value(data, str(y_name)) if _is_h5_container(data) else data[str(y_name)]
        else:
            y_key = _find_first_key(data, _LABEL_KEYS)
            if y_key is None:
                raise KeyError(
                    f"Cannot find label variable in {datapath.name}. Available keys: {list(data.keys())}"
                )
            Y = _read_h5_value(data, y_key) if _is_h5_container(data) else data[y_key]

        Y = _to_1d_label(Y)
        label_len = len(Y)

        views = _extract_views_from_X_names(data)
        if views is None:
            views = _extract_views_from_container_key(data, label_len)
        if views is None:
            views = _extract_views_from_named_vars(data, label_len)
        if views is None:
            views = _extract_views_from_numeric_candidates(data, label_len)

        if views is None or len(views) == 0:
            raise KeyError(
                f"Cannot find feature views in {datapath.name}. Available keys: {list(data.keys())}"
            )

        X = []
        for view in views:
            view = _ensure_2d_view(view, label_len)
            if view.shape[0] != label_len:
                raise ValueError(
                    f"View shape {view.shape} in {datapath.name} does not match label length {label_len}."
                )
            X.append(view.astype(np.float32))

        return X, Y.astype(np.int64)
    finally:
        if isinstance(data, h5py.File):
            data.close()


def _clean_user_path(path_str: Optional[str]) -> Optional[Path]:
    if path_str is None:
        return None

    path_str = str(path_str).strip()
    if path_str == "":
        return None

    if (path_str.startswith('"') and path_str.endswith('"')) or (
        path_str.startswith("'") and path_str.endswith("'")
    ):
        path_str = path_str[1:-1].strip()

    if path_str == "":
        return None

    return Path(path_str).expanduser()


def _resolve_dataset_path(data_name: str, data_root: Optional[str] = None) -> Path:
    data_info = get_dataset_info(data_name)
    p = _clean_user_path(data_root)

    if p is not None:
        if p.suffix.lower() == ".mat":
            if p.exists() and p.is_file():
                return p
            raise FileNotFoundError(f"Dataset file not found: {p}")

        candidate_list = []
        for filename in [data_info["filename"], *data_info.get("fallback_filenames", [])]:
            candidate_list.extend(
                [
                    p / filename,
                    p / data_name / filename,
                ]
            )
        candidate_list.extend(
            [
                p / f"{data_name}.mat",
                p / data_name / f"{data_name}.mat",
                p / data_name,
            ]
        )

        checked = []
        for candidate in candidate_list:
            checked.append(str(candidate))
            if candidate.exists() and candidate.is_file():
                return candidate

        raise FileNotFoundError(
            "Cannot find dataset file under the specified data_root. Checked paths:\n"
            + "\n".join(checked)
        )

    current_dir = Path(__file__).resolve().parent
    candidate_roots = [
        current_dir,
        current_dir / "data",
        current_dir / "data" / "dataset",
        Path.cwd(),
        Path.cwd() / "data",
        Path.cwd() / "data" / "dataset",
    ]

    checked = []
    for root in candidate_roots:
        for filename in [data_info["filename"], *data_info.get("fallback_filenames", [])]:
            for path in [root / filename, root / data_name / filename]:
                checked.append(str(path))
                if path.exists() and path.is_file():
                    return path
        for path in [root / f"{data_name}.mat", root / data_name / f"{data_name}.mat", root / data_name]:
            checked.append(str(path))
            if path.exists() and path.is_file():
                return path

    raise FileNotFoundError("Cannot find dataset file. Checked paths:\n" + "\n".join(checked))


def get_mask(view_num: int, alldata_len: int, missing_rate: float, seed: int = 42):
    if not (0.0 <= missing_rate <= 1.0):
        raise ValueError("missing_rate must be in [0, 1].")

    rng = np.random.default_rng(seed)
    miss_mat = np.ones((alldata_len, view_num), dtype=np.int64)

    complete_num = int((1.0 - missing_rate) * alldata_len)
    complete_num = max(0, min(complete_num, alldata_len))

    for i in range(complete_num, alldata_len):
        observed_view = rng.integers(0, view_num)
        miss_mat[i, :] = 0
        miss_mat[i, observed_view] = 1

    return miss_mat


def _select_views(X_all: List[np.ndarray], data_name: str, view_ids: Optional[List[int]] = None):
    data_info = get_dataset_info(data_name)
    if view_ids is None:
        view_ids = data_info.get("view_ids")
    if view_ids is None:
        view_ids = list(range(min(2, len(X_all))))

    if len(view_ids) != 2:
        raise ValueError(f"This model is dual-view only, but got selected view_ids={view_ids} for {data_name}.")

    max_view_id = len(X_all) - 1
    for v in view_ids:
        if v < 0 or v > max_view_id:
            raise IndexError(
                f"view_ids={view_ids} out of range for dataset {data_name} with {len(X_all)} views."
            )

    return [np.asarray(X_all[v], dtype=np.float32) for v in view_ids], list(view_ids)


def load_data(
    data_name_or_config: Union[str, Dict[str, Any]],
    missrate: Optional[float] = None,
    data_root: Optional[str] = None,
    normalize: Optional[str] = None,
    shuffle: bool = True,
    seed: int = 42,
    view_ids: Optional[List[int]] = None,
):
    if isinstance(data_name_or_config, dict):
        config = data_name_or_config
        data_name = normalize_dataset_name(config.get("dataset"))
        missrate = config.get("training", {}).get("missing_rate") if missrate is None else missrate
        data_root = config.get("data", {}).get("root", data_root)
        normalize = config.get("data", {}).get("normalize", normalize)
        if view_ids is None:
            view_ids = config.get("data", {}).get("view_ids")
    else:
        data_name = normalize_dataset_name(data_name_or_config)

    if missrate is None:
        raise ValueError("missrate cannot be None")

    data_info = get_dataset_info(data_name)
    if normalize is None:
        normalize = data_info.get("normalize", "minmax")

    datapath = _resolve_dataset_path(data_name, data_root)
    X_all, Y = _read_multiview_raw(datapath)
    X_list, selected_view_ids = _select_views(X_all, data_name, view_ids=view_ids)
    Y = np.asarray(Y, dtype=np.int64).reshape(-1)

    if normalize is not None:
        if normalize not in NORMALIZE_CLASS:
            raise ValueError(f"Unsupported normalize mode: {normalize}")
        scalers = [NORMALIZE_CLASS[normalize]() for _ in X_list]
        X_list = [scaler.fit_transform(view).astype(np.float32) for scaler, view in zip(scalers, X_list)]
    else:
        X_list = [view.astype(np.float32) for view in X_list]

    cluster_num = int(len(np.unique(Y)))
    data_num = int(len(Y))
    view_num = int(len(X_list))
    view_dims = [int(view.shape[1]) for view in X_list]

    if shuffle:
        rng = np.random.default_rng(seed)
        index = rng.permutation(data_num)
    else:
        index = np.arange(data_num)

    X_list = [view[index] for view in X_list]
    Y = Y[index]

    miss_mat = get_mask(view_num, data_num, float(missrate), seed=seed)
    miss_vecs = [miss_mat[:, v].copy() for v in range(view_num)]
    Y_list = [Y.copy() for _ in range(view_num)]
    X_masked = [view * miss_mat[:, v][:, np.newaxis] for v, view in enumerate(X_list)]

    return {
        "dataset": data_name,
        "dataset_path": str(datapath),
        "X": X_list,
        "X_masked": X_masked,
        "Y": Y,
        "Y_list": Y_list,
        "mask": miss_mat,
        "Miss_vecs": miss_vecs,
        "cluster_num": cluster_num,
        "data_num": data_num,
        "view_num": view_num,
        "view_dims": view_dims,
        "view_ids": selected_view_ids,
        "normalize": normalize,
        "missing_rate": float(missrate),
    }