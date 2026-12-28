import numpy as np
import pytest
import torch

from wastenet import CLASSES, data


@pytest.fixture
def labels():
    return [c for c in range(len(CLASSES)) for _ in range(100)]


@pytest.mark.parametrize("grouped", [False, True])
def test_split_is_a_stratified_partition(labels, grouped):
    groups = [i // 3 for i in range(len(labels))] if grouped else None
    split = data.make_split(labels, seed=0, groups=groups)
    everything = split["train"] + split["val"] + split["test"]
    assert sorted(everything) == list(range(len(labels)))
    assert len(split["train"]) == pytest.approx(0.7 * len(labels), rel=0.05)
    for part in split.values():
        counts = np.bincount([labels[i] for i in part], minlength=len(CLASSES))
        assert counts.min() > 0.7 * counts.mean()


def test_groups_never_span_splits(labels):
    groups = [i // 4 for i in range(len(labels))]
    split = data.make_split(labels, seed=1, groups=groups)
    seen = [{groups[i] for i in part} for part in split.values()]
    assert not seen[0] & seen[1] and not seen[0] & seen[2] and not seen[1] & seen[2]


def test_split_depends_only_on_seed(labels):
    assert data.make_split(labels, 3) == data.make_split(labels, 3)
    assert data.make_split(labels, 3) != data.make_split(labels, 4)


def test_near_duplicates_are_chained_into_one_group():
    a = torch.tensor([1.0, 0.0, 0.0])
    b = torch.tensor([1.0, 0.1, 0.0])
    c = torch.tensor([1.0, 0.2, 0.0])
    d = torch.tensor([0.0, 0.0, 1.0])
    groups = data.group_near_duplicates(torch.stack([a, b, c, d]), 0.99)
    assert groups[0] == groups[1] == groups[2] != groups[3]


def test_list_images_reports_a_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        data.list_images(tmp_path)


def test_shot_blocks_keep_neighbouring_photos_together():
    items = [(f"Glass/Glass_{n}.jpg", 1) for n in (1, 2, 20, 21, 90)]
    groups = data.group_by_shot_block(items, [0, 1, 2, 3, 0], block=20)
    assert groups[0] == groups[1] == groups[2] == groups[4] != groups[3]
