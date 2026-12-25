"""Tests for the B1+rms report (pyboost.safety)."""

import numpy as np
import pypulseq as pp
import pytest

from pyboost.safety import GAMMA_HZ_PER_T, b1_report


def _one_pulse(total=1.0):
    """A 1 ms rectangular 180 deg pulse (500 Hz) inside `total` seconds."""
    system = pp.Opts()
    seq = pp.Sequence(system)
    rf = pp.make_block_pulse(flip_angle=np.pi, duration=1e-3, system=system)
    seq.add_block(rf)
    seq.add_block(pp.make_delay(total - pp.calc_duration(rf)))
    return seq


def test_rectangular_pulse_matches_theory():
    peak = 500 / GAMMA_HZ_PER_T * 1e6
    out = b1_report(_one_pulse())
    assert out["b1_peak"] == pytest.approx(peak)
    assert out["b1rms"] == pytest.approx(peak * np.sqrt(1e-3), rel=1e-3)


def test_window_is_worst_case_not_average():
    out = b1_report(_one_pulse(total=20.0))
    assert out["b1rms_window"] == pytest.approx(out["b1rms"] * np.sqrt(2), rel=1e-3)


def test_no_rf_gives_zero():
    seq = pp.Sequence()
    seq.add_block(pp.make_delay(1.0))
    assert b1_report(seq)["b1rms"] == 0.0
