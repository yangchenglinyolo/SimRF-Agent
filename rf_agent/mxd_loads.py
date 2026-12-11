"""Measured one-port MXD load models, with explicit frequency support and control-file identities."""
from pathlib import Path
import numpy as np
from tools.hfss.hfss_evidence import read_snp


def read_states(directory, frequencies):
    target=np.asarray(frequencies)
    files=sorted(Path(directory).glob('*.S1P'),key=lambda p:int(p.stem))
    if [int(p.stem) for p in files]!=list(range(64)):
        raise ValueError('The 64 numbered MXD files are required')
    out=[]
    for p in files:
        header=p.read_text('ascii').splitlines()[:5]
        if not header[0].startswith('!Agilent Technologies,E5071B,') or '!Freq\tS11:SOLT2(ON)' not in header or '# Hz S dB R 50' not in header:
            raise ValueError('Unexpected measurement metadata '+p.name)
        frequency,matrix,_=read_snp(p,1)
        if target.min()<frequency[0]-1e-10 or target.max()>frequency[-1]+1e-10:
            raise ValueError('Device extrapolation would be required')
        out.append(np.interp(target,frequency,np.asarray(matrix)[:,0,0]))
    return np.array(out)


def impedances(freq,gamma_a,gamma_b, *, absorber_l_nh=1.2, phase_l2_nh=4.7, phase_l1_nh=2.2):
    """A one-port attaches only between the RF terminal and local ground."""
    za=50*(1+gamma_a)/(1-gamma_a);zb=50*(1+gamma_b)/(1-gamma_b)
    w=2*np.pi*np.asarray(freq)
    if not np.all(np.isfinite(absorber_l_nh)) or np.any(np.asarray(absorber_l_nh) <= 0):
        raise ValueError("Absorber inductance must be finite and positive")
    if not np.all(np.isfinite(phase_l2_nh)) or np.any(np.asarray(phase_l2_nh) <= 0):
        raise ValueError("Phase-branch inductance must be finite and positive")
    if not np.all(np.isfinite(phase_l1_nh)) or np.any(np.asarray(phase_l1_nh) <= 0):
        raise ValueError("First phase-branch inductance must be finite and positive")
    return za+1j*w*phase_l1_nh,za+1j*w*phase_l2_nh,1/(1/zb+1/(1j*w*absorber_l_nh))


def bridge_response(core,f,ga,gb, *, absorber_l_nh=1.2, phase_l2_nh=4.7, phase_l1_nh=2.2):
    from .dual_hybrid_states import loaded
    a1,a2,b=impedances(f,ga,gb,absorber_l_nh=absorber_l_nh,phase_l2_nh=phase_l2_nh,phase_l1_nh=phase_l1_nh)
    za=1/(1/a1+1/a2);zb=50+b
    return loaded(core,(za-50)/(za+50),(zb-50)/(zb+50))


def fixture_response(s,f,ga,gb, *, absorber_l_nh=1.2, phase_l2_nh=4.7, phase_l1_nh=2.2):
    from .dual_hybrid_fixture import sheet_response
    a1,a2,b=impedances(f,ga,gb,absorber_l_nh=absorber_l_nh,phase_l2_nh=phase_l2_nh,phase_l1_nh=phase_l1_nh)
    return sheet_response(s,(a1-50)/(a1+50),(a2-50)/(a2+50),(b-50)/(b+50))
