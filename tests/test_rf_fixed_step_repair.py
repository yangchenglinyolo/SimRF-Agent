from itertools import combinations
import numpy as np
from rf_agent.switch_bias_calibration import select_voltages
from rf_agent.fixed_code_step_repair import repair


def test_center_assignment_is_optimal_under_global_strict_voltage_order():
    axes=np.array([[0,1,3,4,5,6],[0,.4,2,3,3.1,5.1],[0,1,1.6,2.1,2.4,4.]])
    targets=np.array([0,3,1.9])
    ids=select_voltages(axes,targets,0)
    cost=lambda row:sum((axes[i,j]-targets[i])**2 for i,j in enumerate(row))
    assert np.all(np.diff(ids)>0) and ids[0]==0
    assert cost(ids)==min(cost((0,*tail)) for tail in combinations(range(1,6),2))


def test_one_fixed_middle_command_repairs_both_frequencies_and_keeps_endpoints():
    base=np.array([10,14,20])
    grid=base[:,None]+np.arange(-1,2)
    phase=np.array([[[0,0]]*3,[[6.,6.2],[8.,7.2],[9.,9.]],[[12.,12.]]*3])
    high=.8*np.exp(1j*np.deg2rad(phase));low=np.full((3,2),.2)
    selected=repair(base,grid,high,low,.6)
    assert selected['changed_codes']==[1]
    assert selected['centivolts']==[10,13,20]
    # Each frequency separately admits a middle level; neither voltage satisfies both.
    phase[1,:,:]=[[6,8],[8,6],[9,9]]
    assert repair(base,grid,.8*np.exp(1j*np.deg2rad(phase)),low,.6) is None
