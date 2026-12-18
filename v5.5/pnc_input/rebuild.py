"""Recompute RNA features and verify the package inputs without overwriting them."""
import csv
import hashlib
from pathlib import Path

import numpy as np

CORNERS = {'A': (-1, -1), 'C': (-1, 1), 'U': (1, 1), 'G': (1, -1)}


def encode(sequence, structure):
    if not sequence or len(sequence) != len(structure) or set(structure) - set('.()'):
        raise ValueError('Expected one structure symbol per nucleotide')
    points = np.zeros((len(sequence) + 1, 2))  # Count the origin too.
    for i, (base, symbol) in enumerate(zip(sequence, structure)):
        corner = CORNERS[base]
        target = corner if symbol == '.' else (0, 0)
        points[i + 1] = (points[i] + target) * 0.5
    bins = np.clip(np.floor((points + 1) * 4), 0, 7).astype(int)
    slots = bins[:, 0] + 8 * bins[:, 1]
    counts = np.bincount(slots, minlength=64)
    z = (counts - counts.mean()) / counts.std()
    z[counts == 0] = 0
    sums = [np.bincount(slots, weights=axis, minlength=64) for axis in points.T]
    return np.concatenate([z, *sums])

