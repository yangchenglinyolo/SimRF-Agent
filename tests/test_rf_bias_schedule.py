import numpy as np
import pytest

from rf_agent.dual_hybrid_coupled_screen import summarize
from rf_agent.paired_bias_schedule import pair_endpoints
from rf_agent.tier_bias_schedule import phase_coordinate, schedules


def test_two_fixed_bias_rows_use_the_same_physical_commands_at_every_frequency():
    phase = np.linspace(5, 395, 128)
    signal = np.exp(1j * np.deg2rad(phase))
    coordinate = phase_coordinate(signal)
    commands = np.stack([schedules(305, [300], coordinate)[0], schedules(422, [490], coordinate)[0]])
    np.testing.assert_array_equal(commands[:, [0, -1]], [[305, 300], [422, 490]])
    np.testing.assert_array_equal(schedules(305, [300], np.array([0, .5, 1]))[0], [305, 303, 300])
    f = np.arange(3400, 3601, 4)
    waves = np.broadcast_to(signal[None, :, None], (2, 128, len(f)))
    a = np.linspace(.1, 12.8, 128)
    assert summarize(f, waves, a, commands / 100) == summarize(f, waves, a, [3.05, 4.22])
    with pytest.raises(ValueError):
        summarize(f, waves, a, np.broadcast_to(commands[:, :, None], waves.shape))
    with pytest.raises(ValueError):
        phase_coordinate(signal[::-1])


def test_high_power_with_duplicate_phase_code_cannot_win_anchor_selection():
    phase = np.deg2rad(np.linspace(0, 390, 128))
    curve = np.repeat(np.exp(1j * phase)[:, None], 3, axis=1)
    low = np.stack([.2 * curve])
    high = np.stack([.8 * curve, .9 * curve])
    high[1, 8, :] = high[1, 7, :]
    selected = pair_endpoints(low, high, [305], [422, 435], [305, 422])
    assert selected['scanned'] == 2
    assert selected['eligible_counts'] == {'power': 1, 'switch': 1}
    assert selected['choices']['power']['high_start_cv'] == 422
