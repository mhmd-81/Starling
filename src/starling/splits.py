import numpy as np


def dev_heldout(channels, seed=0, dev_frac=0.5):
    """Deterministic split of channel IDs: tune strategy settings on `dev`, report on `heldout` once."""
    channels = sorted(channels)
    order = np.random.default_rng(seed).permutation(len(channels))
    n_dev = int(round(dev_frac * len(channels)))
    dev = sorted(channels[i] for i in order[:n_dev])
    heldout = sorted(channels[i] for i in order[n_dev:])
    return dev, heldout
