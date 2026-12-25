"""B1+rms y B1 máximo calculados desde los pulsos de la secuencia.

No es SAR en W/kg: el SAR depende del paciente y del escáner.
"""

from __future__ import annotations

import numpy as np
import pypulseq as pp

GAMMA_HZ_PER_T = 42.576e6


def b1_report(seq: pp.Sequence, window: float = 10.0) -> dict[str, float]:
    """B1+rms [uT] total y de la peor ventana, y B1 máximo [uT].

    Supone muestras de RF equiespaciadas. Una ventana incluye los pulsos que
    comienzan dentro de ella.
    """
    t, rows = 0.0, []
    for i in sorted(seq.block_events):
        rf = getattr(seq.get_block(i), "rf", None)
        if rf is not None:
            b1 = np.abs(rf.signal) / GAMMA_HZ_PER_T * 1e6
            rows.append((t, np.mean(b1**2) * rf.shape_dur, b1.max()))
        t += seq.block_durations[i]

    if not rows:
        return {"b1rms": 0.0, "b1rms_window": 0.0, "b1_peak": 0.0}

    start, energy, peak = np.array(rows).T
    worst = max(energy[(start >= s) & (start < s + window)].sum() for s in start)
    return {
        "b1rms": float(np.sqrt(energy.sum() / t)),
        "b1rms_window": float(np.sqrt(worst / min(window, t))),
        "b1_peak": float(peak.max()),
    }
