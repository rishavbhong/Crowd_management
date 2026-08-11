"""
Dataset builders for P2PNet crowd counting.

Supported datasets:
  - SHHA  : ShanghaiTech Part A
  - SHHB  : ShanghaiTech Part B
  - UCF_QNRF : UCF-QNRF
  - NWPU  : NWPU-Crowd
  - JHU   : JHU-Crowd++

Each builder returns a callable: data_root -> (train_set, val_set).

List file format (one pair per line):
    relative/path/to/image.jpg  relative/path/to/gt.txt

GT file format (one point per line):
    x y
"""

# ---------------------------------------------------------------------------
# Dataset list file conventions
# Each dataset's train/val list filenames as stored in data_root.
# ---------------------------------------------------------------------------

_DATASET_LIST_FILES = {
    'SHHA': {
        'train_list': 'shanghai_tech_part_a_train.list',
        'eval_list':  'shanghai_tech_part_a_test.list',
    },
    'SHHB': {
        'train_list': 'shanghai_tech_part_b_train.list',
        'eval_list':  'shanghai_tech_part_b_test.list',
    },
    'UCF_QNRF': {
        'train_list': 'ucf_qnrf_train.list',
        'eval_list':  'ucf_qnrf_test.list',
    },
    'NWPU': {
        'train_list': 'nwpu_train.list',
        'eval_list':  'nwpu_val.list',
    },
    'JHU': {
        'train_list': 'jhu_train.list',
        'eval_list':  'jhu_val.list',
    },
}

_VALID_DATASETS = list(_DATASET_LIST_FILES.keys())


def build_dataset(args):
    """
    Build a dataset loader factory for the dataset specified in args.dataset_file.

    Returns:
        A callable: data_root -> (train_set, val_set)

    Raises:
        ValueError: if args.dataset_file is not a recognized dataset name.
    """
    dataset_name = args.dataset_file

    if dataset_name not in _DATASET_LIST_FILES:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. "
            f"Supported datasets: {_VALID_DATASETS}\n"
            f"Check --dataset_file argument."
        )

    list_cfg = _DATASET_LIST_FILES[dataset_name]

    def _loader(data_root):
        from crowd_datasets.SHHA.loading_data import loading_data
        return loading_data(
            data_root,
            train_list=list_cfg['train_list'],
            eval_list=list_cfg['eval_list'],
        )

    return _loader