import numpy as np
import pytest

from rf_agent.dual_hybrid_coupled_screen import summarize


def test_joint_phase_coverage_requires_order_and_a_common_power_band():
    f = np.arange(3400, 3601, 4)
    a = np.linspace(.8, 11.6, 128)
    phase = np.linspace(172., 562., len(a))
    z = np.sqrt([.2, .95])[:, None, None] * np.exp(1j*np.deg2rad(phase))[None, :, None]
    z = np.repeat(z, len(f), axis=2)
    clean = summarize(f, z, a, [1., 4.7])
    assert clean["minimum_shared_deg"] == pytest.approx(390.)
    assert clean["power_and_phase_qualifying_mhz"] == f.tolist()
    z[1, 30, 0] *= np.exp(-1j*np.deg2rad(4.))
    z[1, 45, -1] *= .6
    changed = summarize(f, z, a, [1., 4.7])
    assert changed["reversals"] == 1
    assert changed["phase_qualifying_mhz"] == f[1:].tolist()
    assert changed["power_and_phase_qualifying_mhz"] == f[1:-1].tolist()
    assert changed["high_band_range"][0] == pytest.approx(.95*.6**2)
    with pytest.raises(ValueError):
        summarize(f, z, a[::-1], [1., 4.7])
    assert summarize(f, z, np.stack([a, a+.1]), [1., 4.7]) == changed
    with pytest.raises(ValueError):
        summarize(f, z, np.stack([a, a[::-1]]), [1., 4.7])
