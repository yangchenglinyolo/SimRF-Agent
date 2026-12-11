"""Maximum available transducer gain of a strictly dissipative native two-port."""
import numpy as np


def matching_limits(matrix):
    """Lossless independent source/load matches at one frequency per matrix, with full S12 feedback."""
    s = np.asarray(matrix, dtype=complex)
    if s.shape[-2:] != (2, 2) or not s.size or not np.isfinite(s).all():
        raise ValueError("Expected finite two-port S matrices at real, equal reference impedances")
    if np.any(np.linalg.svd(s, compute_uv=False)[..., 0] >= 1-1e-12):
        raise ValueError("The conjugate-match witness requires a strictly dissipative two-port")
    a, b = s[..., 0, 0], s[..., 0, 1]
    c, d = s[..., 1, 0], s[..., 1, 1]
    det = a*d-b*c
    q = 1-abs(a)**2-abs(d)**2+abs(det)**2
    twice_product = 2*abs(b*c)
    if np.any(q <= twice_product):
        raise ValueError("Maximum available gain is numerically degenerate")
    radical = np.sqrt((q-twice_product)*(q+twice_product))
    transmission = abs(c)**2
    limit = 2*transmission/(q+radical)
    # The rationalized roots remain well-defined for matched or unilateral devices.
    gs = 2*(a-det*d.conj()).conj()/(1+abs(a)**2-abs(d)**2-abs(det)**2+radical)
    gl = 2*(d-det*a.conj()).conj()/(1+abs(d)**2-abs(a)**2-abs(det)**2+radical)
    if np.any(abs(gs) >= 1) or np.any(abs(gl) >= 1):
        raise ValueError("Simultaneous conjugate match has no strictly passive witness")
    np.testing.assert_allclose(gs.conj(), a+b*c*gl/(1-d*gl), rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(gl.conj(), d+b*c*gs/(1-a*gs), rtol=1e-9, atol=1e-10)
    witness = transmission*(1-abs(gs)**2)*(1-abs(gl)**2)/abs(1-a*gs-d*gl+det*gs*gl)**2
    np.testing.assert_allclose(witness,limit,rtol=1e-9,atol=1e-12)
    input_only = transmission/(1-abs(a)**2)
    output_only = transmission/(1-abs(d)**2)
    if np.any(limit > 1+1e-10) or np.any(limit+1e-10 < np.maximum(input_only,output_only)):
        raise ValueError("Bound violates passivity or a feasible one-port match")
    ri = lambda z: np.stack([z.real,z.imag],axis=-1).tolist()
    return dict(matched_power=transmission.tolist(),input_only=input_only.tolist(),output_only=output_only.tolist(),
                bilateral=limit.tolist(),source_gamma_ri=ri(gs),load_gamma_ri=ri(gl))


def replay(card):
    from hub.rag.corpus import path_for
    from tools.hfss.hfss_evidence import read_snp
    from .tandem_high_result import replay as original
    from .native_adaptive_history import verified_history, check_solver_matrices

    base=original(card)
    data=card["details"]["tandem_high_probe"]
    run,=card["details"]["native_runs"]
    f,band,_=read_snp(path_for(run["export"]),2)
    direct_f,spots,_=read_snp(path_for(data["direct"]),2)
    obs=base["observed"]
    passes=verified_history(path_for(data["pass_report"]),path_for(run["convergence"]),
                            np.asarray(spots)[obs["selected_index"]],obs["adaptive_ghz"])
    check_solver_matrices([path_for(p) for p in data["pass_files"]],passes,obs["adaptive_ghz"])
    band_limits,direct_limits,tail=(matching_limits(m) for m in (band,spots,passes[-3:]))
    j=obs["selected_index"]
    np.testing.assert_allclose(direct_limits["input_only"],obs["direct"]["transmitted_per_accepted"],rtol=0,atol=1e-12)
    np.testing.assert_allclose(tail["bilateral"][-1],direct_limits["bilateral"][j],rtol=0,atol=1e-10)
    return dict(case_id=card["id"],observed=dict(code=obs["code"],a_v=obs["a_v"],b_v=obs["b_v"],
                direct_mhz=obs["direct_mhz"],direct_matched_power=obs["direct"]["transmitted"],
                direct_output_return_power=(abs(np.asarray(spots)[:,1,1])**2).tolist()),
                bound=dict(notice="电路级预测，未经 HFSS 验证",band_mhz=np.rint(np.asarray(f)*1000).astype(int).tolist(),
                    direct_mhz=np.rint(np.asarray(direct_f)*1000).astype(int).tolist(),adaptive_ghz=obs["adaptive_ghz"],
                    direct=direct_limits,band=band_limits,last_three_passes=tail,
                    scope="Upper bound derived from the intact HFSS two-port at each frequency, with separate ideal lossless source and load matching. No matching network has been realized; the internal network and command stay fixed."),
                evidence=[run["project"],data["direct"],run["export"],run["convergence"],data["pass_report"],*data["pass_files"]],
                proposal=dict(action="compare_internal_B_bias_at_fixed_A",fixed_A_V=obs["a_v"],reference_B_V=obs["b_v"],
                    fixed="Copper, fixed 50-ohm resistors, ports, matching inductors and both A bias branches.",
                    observable="P2 output power and net flux into the same two fixed-resistor neighborhoods at 3.6 GHz.",
                    condition="Test the internal load hypothesis for this one retimed high command. Keep the external reference planes matched for HFSS verification."))
