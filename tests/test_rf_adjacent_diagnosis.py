"""Prevent port-order, pass-selection and per-frequency bias errors in physical feedback."""
import csv
import numpy as np
import pytest
from rf_agent.native_adaptive_history import adaptive_solver_files, verified_history, last_pass_comparison, check_solver_matrices


def test_pass_file_discovery_accepts_native_variation_ids_and_rejects_ambiguity(tmp_path):
    first = tmp_path / "DV100_SOL98_M1_V165.sd"
    second = tmp_path / "DV100_SOL98_M2_V169.sd"
    for path in (second, first, tmp_path / "DV100_SOL98_M10_V0.sd"):
        path.touch()
    assert adaptive_solver_files(tmp_path, 2) == [first, second]
    (tmp_path / "DV100_SOL98_M2_V0.sd").touch()
    with pytest.raises(ValueError, match="adaptive pass 2"):
        adaptive_solver_files(tmp_path, 2)
from rf_agent.dual_hybrid_power_limits import power_limits
from rf_agent.dual_hybrid_bias_path import center_path


def test_adaptive_report_keeps_pass_numbers_and_touchstone_order(tmp_path):
    log=tmp_path/'solve.conv'
    log.write_text('Completed : 2\nConverged : Yes\n')
    report=tmp_path/'result.csv'
    headings=['Freq [GHz]','Pass []']+[f'{s}(S(P{i},P{j})) []' for j in (1,2) for i in (1,2) for s in ('re','im')]
    with report.open('w',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(headings)
        writer.writerow([3.4,1,0,.1,.3,.2,.29,.21,0,-.1])
        writer.writerow([3.4,2,0,.1,.4,.2,.39,.21,0,-.1])
        writer.writerow([3.4,3,*([float('nan')]*8)])
    native=np.array([[.1j,.39+.21j],[.4+.2j,-.1j]])
    matrices=verified_history(report,log,native,3.4)
    assert matrices.shape==(2,2,2)
    assert matrices[0,1,0]==pytest.approx(.3+.2j)
    with pytest.raises(ValueError,match='final pass'):
        verified_history(report,log,native.T,3.4)
    report.write_text(report.read_text().replace('3.4,2,','3.4,1,'))
    with pytest.raises(ValueError,match='sequence'):
        verified_history(report,log,native,3.4)


def test_tail_compares_every_pair_including_wrap():
    one=np.zeros((3,2,2),dtype=complex)
    two=one.copy()
    one[:,1,0]=np.exp(1j*np.deg2rad([178,179,-179]))
    two[:,1,0]=np.exp(1j*np.deg2rad([-177,-176,-175]))
    change=last_pass_comparison(one,two)
    np.testing.assert_allclose(change,[[5,4,2],[6,5,3],[7,6,4]],atol=1e-12)
    one[-1,1,0]=0
    with pytest.raises(ValueError,match='Undefined'):
        last_pass_comparison(one,two)


def test_solver_pass_file_crosscheck_catches_stale_early_row(tmp_path):
    rows = np.array([[[0j,.2j],[.3j,0j]],[[0j,.25j],[.31j,0j]]])
    files = []
    for i,matrix in enumerate(rows,1):
        path = tmp_path/f"pass{i}.sd"
        values = "\n".join(f"c({v.real}, {v.imag})" for v in matrix.ravel())
        path.write_text(f"AdaptivePass={i}\nFrequency=3400000000\n$begin 'SMatrix'\n{values}\n$end 'SMatrix'")
        files.append(path)
    assert check_solver_matrices(files,rows,3.4) == 0
    rows[0,1,0] *= .5
    with pytest.raises(ValueError,match="pass 1"):
        check_solver_matrices(files,rows,3.4)


def test_power_ceiling_cannot_switch_bias_at_a_band_edge():
    # Code 0 can reach .95 at either frequency but requires different B commands.
    p=np.array([[[.95,.1],[.2,.95]],[[.92,.94],[.4,.31]]])
    result=power_limits(p,[1,2],[3500,3600],3500)
    assert result['center_above_high_target_codes']==2
    assert result['band_above_high_target_codes']==1
    assert result['limiting_code']==0
    assert result['band_fixed_high_ceiling']==pytest.approx(.2)
    assert result['center_selected_high_band_floor']==pytest.approx(.1)
    assert result['phase_constrained'] is False
    with pytest.raises(ValueError):
        power_limits(p,[2,1],[3500,3600],3500)


def test_center_path_minimax_agrees_with_exhaustive_small_grid():
    from itertools import product
    phi=np.array([[178,177,176],[180,182,185],[184,186,189],[188,190,193]],float)
    p=np.array([[.75,.85,.9],[.9,.6,.75],[.7,.9,.95],[.88,.71,.94]])
    z=np.sqrt(p)*np.exp(1j*np.deg2rad(phi))
    eligible=np.ones_like(p,bool)
    eligible[0,2]=False
    test=center_path(z,[1,2,3],[177,182,186,191],178,goal=10,limit=5,endpoint_slack=3,
                     power_target=.9,phase_window=10,eligible=eligible)
    feasible=[]
    for path in product(range(3),repeat=4):
        phase=phi[np.arange(4),path]
        if (eligible[np.arange(4),path].all() and 175<=phase[0]<=178 and 188<=phase[-1]<=191 and
                (np.diff(phase)>=0).all() and (np.diff(phase)<=5).all()):
            feasible.append(np.maximum(0,.9-p[np.arange(4),path]).max())
    assert test['worst_power_error']==pytest.approx(min(feasible))
    assert abs(test['start_deg']-phi[0,test['indices'][0]])<1e-8
    assert test['end_deg']>180
    eligible[2]=False
    assert center_path(z,[1,2,3],[177,182,186,191],178,goal=10,limit=5,endpoint_slack=3,
                       eligible=eligible) is None
