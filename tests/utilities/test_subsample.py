import numpy as np
import pytest

from litdata.utilities.subsample import (
    shuffle_lists_together,
    subsample_filenames_and_roi,
)


def test_shuffle_lists_together():
    list1 = [i**2 for i in range(10)]
    list2 = [i**4 for i in range(10)]

    shuffled_l1, shuffled_l2 = shuffle_lists_together(list1, list2)

    assert all(shuffled_l1[i] ** 2 == shuffled_l2[i] for i in range(len(list1)))
    assert all(shuffled_l1[i] ** 2 == shuffled_l2[i] for i in range(len(list1)))

    l1 = [32, 54, 21]
    l2 = ["Apple", "Mango", "Orange", "Lichi"]
    with pytest.raises(ValueError, match="Lists must be of the same size"):
        shuffle_lists_together(l1, l2, random_seed_sampler=np.random.RandomState([17]))

    l1 = [32, 54, 21, 57]
    l2 = ["Apple", "Mango", "Orange", "Lichi"]
    shuffled_l1, shuffled_l2 = shuffle_lists_together(l1, l2, random_seed_sampler=np.random.RandomState([17, 90, 21]))

    assert all(l2[l1.index(shuffled_l1[i])] == shuffled_l2[i] for i in range(len(shuffled_l1)))
    assert all(l2[l1.index(shuffled_l1[i])] == shuffled_l2[i] for i in range(len(shuffled_l1)))


def test_subsample_filenames_and_roi():
    my_chunks = [
        {"filename": "1.txt"},
        {"filename": "2.txt"},
        {"filename": "3.txt"},
        {"filename": "4.txt"},
        {"filename": "5.txt"},
    ]

    roi_list = [(0, 50), (0, 25), (0, 75), (0, 35), (0, 5)]

    total_chunk_roi_length = sum([roi[1] - roi[0] for roi in roi_list])

    subsample = 0.42

    target = int(total_chunk_roi_length * subsample)

    _, roi_list, _, left_roi = subsample_filenames_and_roi(my_chunks, roi_list, target)

    assert target == sum([roi[1] - roi[0] for roi in roi_list])
    assert (total_chunk_roi_length - target) == sum(_roi[1] - _roi[0] for _roi in left_roi)


def test_subsample_filenames_and_roi_exact():
    my_chunks = [
        {"filename": "1.txt"},
        {"filename": "2.txt"},
        {"filename": "3.txt"},
        {"filename": "4.txt"},
    ]

    roi_list = [(0, 50), (0, 50), (0, 50), (0, 50)]

    total_chunk_roi_length = sum([roi[1] - roi[0] for roi in roi_list])

    subsample = 0.5

    target = int(total_chunk_roi_length * subsample)

    _, roi_list, _, right_roi = subsample_filenames_and_roi(my_chunks, roi_list, target)

    assert len(roi_list) == 2
    assert len(right_roi) == 2
    assert target == sum([roi[1] - roi[0] for roi in roi_list])
    assert (total_chunk_roi_length - target) == np.sum(right_roi)


def test_subsample_filenames_and_roi_validation_and_boundaries():
    my_chunks = [{"filename": "1.txt"}, {"filename": "2.txt"}]
    my_rois = [(0, 50), (0, 50)]

    # item_count == 0 returns empty selection and intact remainder (including empty inputs)
    assert subsample_filenames_and_roi(my_chunks, my_rois, 0) == ([], [], my_chunks, my_rois)
    assert subsample_filenames_and_roi([], [], 0) == ([], [], [], [])

    # item_count == total consumes all chunks cleanly
    files, rois, left_chunks, left_rois = subsample_filenames_and_roi(my_chunks, my_rois, 100)
    assert files == ["1.txt", "2.txt"]
    assert rois == [(0, 50), (0, 50)]
    assert left_chunks == []
    assert left_rois == []

    # item_count exceeding total available items must raise ValueError (not corrupt ROIs)
    with pytest.raises(ValueError, match="exceeds available items"):
        subsample_filenames_and_roi(my_chunks, my_rois, 1000)

    # Empty roi_list with positive item_count must raise clear ValueError
    with pytest.raises(ValueError, match="exceeds available items"):
        subsample_filenames_and_roi([], [], 5)

    # Negative item_count must raise ValueError
    with pytest.raises(ValueError, match="non-negative"):
        subsample_filenames_and_roi(my_chunks, my_rois, -5)

    # Mismatched lengths must raise ValueError
    with pytest.raises(ValueError, match="same length"):
        subsample_filenames_and_roi(my_chunks, [(0, 50)], 10)

    # Invalid ROI bounds (negative start or start > end) must raise ValueError
    with pytest.raises(ValueError, match="Invalid ROI bounds"):
        subsample_filenames_and_roi([{"filename": "1.txt"}], [(10, 5)], 2)
    with pytest.raises(ValueError, match="Invalid ROI bounds"):
        subsample_filenames_and_roi([{"filename": "1.txt"}], [(-1, 5)], 2)

    # Non-integer / bool item_count must raise TypeError
    with pytest.raises(TypeError, match="integer"):
        subsample_filenames_and_roi(my_chunks, my_rois, True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="integer"):
        subsample_filenames_and_roi(my_chunks, my_rois, 1.5)  # type: ignore[arg-type]

    # Boundary split with leading zero-length ROI returns plain Python ints and valid bounds
    zero_chunks = [{"filename": "0.txt"}, {"filename": "1.txt"}, {"filename": "2.txt"}]
    zero_rois = [(0, 0), (0, 10), (0, 10)]
    files, rois, left_chunks, left_rois = subsample_filenames_and_roi(zero_chunks, zero_rois, 4)
    assert files == ["0.txt", "1.txt"]
    assert rois == [(0, 0), (0, 4)]
    assert left_chunks == zero_chunks[1:]
    assert left_rois == [(4, 10), (0, 10)]
    assert all(type(v) is int for pair in rois + left_rois for v in pair)
