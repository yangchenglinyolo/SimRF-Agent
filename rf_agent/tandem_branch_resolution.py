"""Determine whether the sign of each ordered phase increment survives the sampled adaptive-pass history."""
import numpy as np
from hub.rag.corpus import path_for
from .native_adaptive_history import last_pass_comparison,verified_history,check_solver_matrices
from .tandem_branch_result import replay as result
from tools.hfss.hfss_evidence import read_snp


def replay(case):
    data=result(case);d=case['details'];histories=[]
    for run,r in zip(d['native_runs'],d['tandem_branch_split']['states'],strict=True):
        f,s,_=read_snp(path_for(r['direct']),2)
        history=verified_history(path_for(r['pass_report']),path_for(run['convergence']),s[0],3.4)
        check_solver_matrices([path_for(k) for k in r['matrices']],history,3.4)
        histories.append(history)
    detail=[]
    for a,b in zip(histories[:-1],histories[1:]):
        v=last_pass_comparison(a,b)
        detail.append(dict(pairing_deg=v.tolist(),minimum_deg=float(v.min()),maximum_deg=float(v.max()),final_deg=float(v[-1,-1]),
                           consistently_positive=bool(np.all(v>0)),consistently_negative=bool(np.all(v<0))))
    data['observed']['signed_mesh_steps']=detail
    data['observed']['insertion_sign_resolved_at_adaptive_frequency']=all(q['consistently_positive'] for q in detail)
    data['scope']+=' The nine tail pairings per increment are a mesh-resolution diagnostic at 3.4 GHz; they are not statistical confidence limits.'
    return data

