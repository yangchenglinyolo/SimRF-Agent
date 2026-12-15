import numpy as np

from rf_agent.sheet_reaction import finite_reaction
from rf_agent.surface_reaction import triangle_integral


def test_shunt_change_matches_loaded_reciprocal_through():
    # Matched 50-ohm two-port line with a variable shunt admittance at its center.
    def network(y):
        t = 2/(2+50*y)
        return np.array([[t-1,t],[t,t-1]]), np.full((1,1,2),10*t)
    ya, yb = .01+.04j, .04-.075j
    a, va = network(ya)
    b, vb = network(yb)
    np.testing.assert_allclose(finite_reaction(np.array([yb-ya]),va,vb)[0], b-a, atol=1e-13)


def test_exact_affine_product_across_different_surface_triangulations():
    points = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0]], dtype=float)
    first = points[[[0,1,2],[0,2,3]]]
    second = points[[[0,1,3],[1,2,3]]]
    left = np.zeros((2,3,2,2), complex)
    right = np.zeros_like(left)
    left[:,:,0,0] = (1+1j)*first[:,:,0]
    right[:,:,0,1] = (2-3j)*(second[:,:,0]+second[:,:,1])
    left[:,:,1,0] = 2j*first[:,:,1]
    right[:,:,1,1] = 3j*second[:,:,1]
    result, area = triangle_integral((first,left),(second,right))
    expected = np.zeros((2,2), complex)
    expected[1,0] = ((1+1j)*(2-3j)*(1/3+1/4)-2) * 1e-6
    np.testing.assert_allclose(result, expected, atol=1e-18)
    np.testing.assert_allclose(area,1)
    reverse, _ = triangle_integral((second,right),(first,left))
    np.testing.assert_allclose(reverse,result.T,atol=1e-18)
