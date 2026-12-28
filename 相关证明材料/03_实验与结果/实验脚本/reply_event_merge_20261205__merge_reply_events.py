"""Group nearby yes proposals using a detectable pause and speech restart."""

from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reply_endpoints_20261205"))
from endpoint_features import STEP_MS


# The released trigger can use two consecutive 250 ms decisions.
FOLLOW_MS = 500


def has_run(mask, duration_ms):
    count = duration_ms // STEP_MS
    return len(mask) >= count and bool(np.lib.stride_tricks.sliding_window_view(mask, count).all(axis=1).any())


def same_reply(signal, proposal, official):
    """Require a quiet tail and no independently audible restart by the coarse event."""
    energy = signal[max(0, proposal-500)//STEP_MS:official//STEP_MS+1]
    before = min(500, proposal) // STEP_MS
    speech = np.percentile(energy[:before], 85)
    floor = np.percentile(energy, 15)
    threshold = max(.040 * speech, 2.5 * floor)
    later = energy[before:]
    active = later > threshold
    quiet_length = 60 // STEP_MS
    if len(active) < quiet_length:
        return False
    quiet = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(~active, quiet_length).all(axis=1))
    if not len(quiet):
        return False
    return not has_run(active[quiet[0]+quiet_length:], 50)


def merge(official, proposals, power):
    """Apply only to endpoint additions. Retain every supplied official event."""
    signal = power.sum(axis=1) if power.ndim == 2 else power
    additions = []
    decisions = []
    next_endpoint = -1
    for proposal in proposals:
        previous = np.searchsorted(official, proposal - 1000)
        where = np.searchsorted(official, proposal + 250, side="right")
        if previous < where:
            decisions.append((int(proposal), int(official[previous]), "existing_overlap"))
            continue
        if where < len(official) and official[where] - proposal <= FOLLOW_MS:
            if same_reply(signal, proposal, official[where]):
                decisions.append((int(proposal), int(official[where]), "quiet_tail"))
                continue
        if proposal < next_endpoint:
            decisions.append((int(proposal), int(additions[-1]), "recent_proposal"))
            continue
        additions.append(proposal)
        next_endpoint = proposal + 1250
    return np.sort(np.r_[official, np.asarray(additions, dtype=np.int64)]), decisions
