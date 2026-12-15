import numpy as np

from rf_agent.termination_contrast import components, reversal_witness


def test_load_return_can_cancel_input_reflection_at_a_finite_load():
    # For the first arm the reflected wave is 0.1 - 0.5 Gamma_L.
    a = np.array([[.1, -.625], [.8, 0.]])
    b = np.array([[.08, 0.], [.7, 0.]])
    np.testing.assert_allclose(components(a, 75.), [.01, .01, -.02, 0.], atol=1e-14)
    at_lo = components(b, 50.)[-1] - components(a, 50.)[-1]
    at_hi = components(b, 100.)[-1] - components(a, 100.)[-1]
    assert at_lo < 0 < at_hi
    left, right = reversal_witness(a, b)
    assert left <= 50*1.04/.96 <= right
    assert right-left < 1e-8


def test_nonreciprocal_isolation_and_equal_endpoints():
    circulator = np.array([[0.,0.,1.], [1.,0.,0.], [0.,1.,0.]])
    np.testing.assert_array_equal(components(circulator, 100.), [0.]*4)
    assert reversal_witness(circulator, circulator) is None


def test_multiple_reflections_at_the_loaded_port_are_included():
    s = np.array([[.12j, .25], [.5j, .4j]])
    g = 1/3
    incident = np.linalg.solve(np.eye(2)-np.diag([0.,g])@s, [1.,0.])
    expected = abs((s@incident)[0])**2
    actual = components(s, 100.)
    np.testing.assert_allclose([sum(actual[:3]), actual[-1]], expected)
