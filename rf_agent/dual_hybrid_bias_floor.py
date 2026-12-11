"""Pick an interior bias that discriminates an unresolved low-power notch, without fitting a voltage at each frequency."""
import numpy as np


def choose(volts, frequency_ghz, matrix, anchor_volts, native, target=.1):
    volts=np.asarray(volts);f=np.asarray(frequency_ghz);m=np.asarray(matrix)
    if (m.shape!=(len(volts),len(f),2,2) or len(volts)<3 or not np.isfinite(m).all() or not np.all(np.diff(volts)>0)
        or len(anchor_volts)!=3 or sorted(anchor_volts)!=list(anchor_volts) or len(native)!=3):
        raise ValueError("Expected a complete ordered bias sweep and three matched native anchors")
    center,=np.flatnonzero(np.isclose(f,3.5,rtol=0,atol=1e-10))
    powers=abs(m[:,center,1,0])**2
    if any(not np.isfinite(x) or x<=target for x in native[:2]):
        raise ValueError("The native low and middle commands must both exceed the target")
    inside=np.flatnonzero((volts>anchor_volts[0])&(volts<anchor_volts[1]))
    if len(inside)==0:raise ValueError("No untested bias inside the measured interval")
    best=inside[np.argmin(powers[inside])]
    by_bias=[int(np.flatnonzero(np.isclose(volts,v,rtol=0,atol=1e-8))[0]) for v in anchor_volts]
    if powers[best]>=min(powers[by_bias[:2]]):raise ValueError("No interior ADS minimum")
    return dict(status="candidate",notice="电路级预测，未经 HFSS 验证",test="probe_interior_b_voltage",bias_v=float(volts[best]),
        criterion="Freeze this B voltage over the full band. Compare center absolute error, full-band worst low error, ordering and fixed A-code phase against the prior low command. A single probe does not establish the optimal voltage.",
        low_target=target,anchor_volts=list(anchor_volts),native_anchor_power=list(native),ads_anchor_power=powers[by_bias].tolist(),
        ads_probe_power=float(powers[best]),tested_bias_count=len(volts))


def diode_tables(ghz, device_z, original_sheet_l_nh, hardware_l_nh):
    """Keep the old positive shunt L and compensate its fixed susceptance in the frequency-dependent C."""
    w=2*np.pi*np.asarray(ghz);y=1/np.asarray(device_z)
    extra=1/original_sheet_l_nh-1/hardware_l_nh
    rp=1/y.real;cp=1000*(y.imag+extra/w)/w
    if np.any(rp<=0) or np.any(cp<=0) or not np.isfinite(rp+cp).all():raise ValueError("Invalid positive parallel decomposition")
    np.testing.assert_allclose(1/rp+1j*(w*cp/1000-1/(w*original_sheet_l_nh)),y+1/(1j*w*hardware_l_nh),atol=1e-12,rtol=0)
    return rp,cp
