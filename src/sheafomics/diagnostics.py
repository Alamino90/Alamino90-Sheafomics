"""Data checks run by ``sheafomics check`` and stored in every report."""
from __future__ import annotations

import numpy as np


def diagnose(data, sheaf=None, min_group: int = 20, max_missing: float = 0.2) -> list:
    """Return a list of human-readable concerns about the data (empty list = nothing found)."""
    notes = []
    if data.groups is not None:
        small = {g: int(n) for g, n in data.groups.value_counts().items() if n < min_group}
        if small:
            notes.append(f"small groups {small}: correlations (and permutation tests) are unstable below {min_group} samples")
    miss = data.X.isna().mean()
    for layer, frac in miss.groupby(level=1).mean().items():
        if frac > max_missing:
            notes.append(f"layer {layer}: {100 * frac:.0f}% missing values")
    if data.groups is not None:
        flat = []
        for g, sub in data.X.groupby(data.groups.to_numpy()):
            flat += [f"{c[0]}|{c[1]} ({g})" for c in sub.columns[(sub.std(ddof=0) == 0).to_numpy()]]
        if flat:
            notes.append(f"{len(flat)} coordinates are constant within a group (correlation undefined), e.g. {flat[:3]}")
    if data.groups is not None and data.groups.nunique() == 2:
        sds = data.X.groupby(data.groups.to_numpy()).std(ddof=0).replace(0, np.nan)
        ratio = (sds.max() / sds.min()).dropna()
        if len(ratio) and float(np.quantile(ratio, 0.9)) > 1.5:
            notes.append(f"the spread of many coordinates differs between the groups (90th percentile of the SD ratio "
                         f"{float(np.quantile(ratio, 0.9)):.1f}); consider compare.center = 'standardise' (calibrated under "
                         "variance changes; costs a little relation-level power)")
    if sheaf is not None and hasattr(sheaf, "a_idx") and len(sheaf.labels):
        w, r = sheaf.fit_weights(data)
        bad = [lab for lab, rr, sg in zip(sheaf.labels, r, sheaf.signs) if abs(rr) > 0.1 and np.sign(rr) != sg]
        if bad:
            notes.append(f"{len(bad)} of {len(r)} relations have a pooled data correlation whose sign disagrees with the "
                         f"prior sign (|r| > 0.1), e.g. {bad[:3]}")
    return notes
