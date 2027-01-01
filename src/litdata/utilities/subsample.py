from typing import Any

import numpy as np


def shuffle_lists_together(
    list1: list[Any], list2: list[Any], random_seed_sampler: np.random.RandomState | None = None, seed: int = 42
) -> tuple[list[Any], list[Any]]:
    """Shuffles list1 and applies the same shuffle order to list2.

    Args:
        list1: The first list to shuffle.
        list2: The second list to shuffle in correspondence with list1.
        random_seed_sampler: Random seed sampler to be used for shuffling
        seed: Seed to use in case random_seed_sampler is not provided

    Returns:
        A tuple containing the shuffled versions of list1 and list2.

    """
    # Sanity check
    if len(list1) != len(list2):
        raise ValueError("Lists must be of the same size.")

    if random_seed_sampler is None:
        random_seed_sampler = np.random.RandomState([seed])

    # Shuffle the first list
    shuffled_indices = list(range(len(list1)))

    shuffled_indices = random_seed_sampler.permutation(shuffled_indices).tolist()

    # Apply the same shuffle order to the second list
    shuffled_list1 = [list1[i] for i in shuffled_indices]
    shuffled_list2 = [list2[i] for i in shuffled_indices]

    # Return the shuffled lists
    return shuffled_list1, shuffled_list2


def subsample_filenames_and_roi(
    chunks: list[dict[str, Any]], roi_list: list[tuple[int, int]], item_count: int
) -> tuple[list[str], list[tuple[int, int]], list[dict[str, Any]], list[tuple[int, int]]]:
    if len(chunks) != len(roi_list):
        raise ValueError(f"chunks and roi_list must have the same length, got {len(chunks)} and {len(roi_list)}.")

    if isinstance(item_count, bool) or not isinstance(item_count, (int, np.integer)):
        raise TypeError(f"item_count must be an integer, got {type(item_count).__name__}.")
    item_count = int(item_count)

    if item_count < 0:
        raise ValueError(f"item_count must be non-negative, got {item_count}.")

    roi_lengths: list[int] = []
    for start, end in roi_list:
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, (int, np.integer))
            or not isinstance(end, (int, np.integer))
        ):
            raise TypeError(f"ROI bounds must be integers, got ({start!r}, {end!r}).")
        start_i, end_i = int(start), int(end)
        if start_i < 0 or end_i < start_i:
            raise ValueError(f"Invalid ROI bounds ({start_i}, {end_i}): expected 0 <= start <= end.")
        roi_lengths.append(end_i - start_i)

    if item_count == 0:
        return [], [], chunks, roi_list

    total_items = sum(roi_lengths)
    if item_count > total_items:
        raise ValueError(f"Requested item_count ({item_count}) exceeds available items ({total_items}).")

    cumsum_sizes = np.cumsum(roi_lengths)

    match = int(np.argmax(cumsum_sizes >= item_count))

    exact_item_count_match = int(cumsum_sizes[match]) == item_count

    subsampled_filenames = [c["filename"] for c in chunks[: match + 1]]
    subsampled_chunk_roi = [(int(s), int(e)) for s, e in roi_list[: match + 1]]
    # bcoz tuple doesn't support item assignment
    subsampled_chunk_roi[-1] = (
        subsampled_chunk_roi[-1][0],
        int(subsampled_chunk_roi[-1][1] - (int(cumsum_sizes[match]) - item_count)),
    )

    assert sum(_chnk[1] - _chnk[0] for _chnk in subsampled_chunk_roi) == item_count

    if exact_item_count_match:
        match += 1  # start from next chunk
    left_over_chunks = chunks[match:]
    left_over_chunk_roi = [(int(s), int(e)) for s, e in roi_list[match:]]

    if not exact_item_count_match:
        # bcoz tuple doesn't support item assignment
        left_over_chunk_roi[0] = subsampled_chunk_roi[-1][1], left_over_chunk_roi[0][1]  # start from next chunk

    return (
        subsampled_filenames,
        subsampled_chunk_roi,
        left_over_chunks,
        left_over_chunk_roi,
    )
