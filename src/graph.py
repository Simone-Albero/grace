"""Uniform samples of rows: sample_halves draws the rows a class is read on, in two halves."""

from __future__ import annotations

__all__ = ["sample_halves"]

import numpy as np


def sample_halves(
    n: int, max_samples: int | None, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the two halves of a uniform sample of range(n), each ascending.

    The sample is the first max_samples rows of one random order of
    range(n), fixed by seed, or every row when max_samples is None or
    n <= max_samples; half A holds the even positions of that order,
    half B the odd ones. The order does not depend on max_samples, so a
    larger max_samples keeps the same rows and more, and no row changes
    half (nested samples). Half A builds the structure of its class (its
    cells and regions), the rows outside it judge them.

    Args:
        n: The rows to sample from, >= 0.
        max_samples: The most rows kept, >= 1; every row when None.
        seed: The seed of the order.

    Returns:
        The positions of half A and of half B, int64, ascending and
        disjoint: A holds ceil(k / 2) of the k rows kept, B the others
        (B is empty when k = 1, both when n = 0).
    """
    order = np.random.default_rng(seed).permutation(n)
    if max_samples is not None and n > max_samples:
        order = order[:max_samples]
    return (
        np.sort(order[0::2]).astype(np.int64),
        np.sort(order[1::2]).astype(np.int64),
    )
