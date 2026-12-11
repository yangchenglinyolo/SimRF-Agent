"""Replay a chapter-nine case's archived sweep provenance and 50-ohm comparison."""
import json
import math
from pathlib import Path

from hub.rag.corpus import path_for
from .hfss_basis_matrices import audit_sweep_export


METHOD_ID = 'ch9-method-native-sweep-matrices'


def replay(case, method):
    rows=method['details']['frequency_audits'].get(case['id'])
    if not rows:
        raise ValueError("No native frequency audit is registered for this case")
    runs={run['project']:run for run in case['details']['native_runs']}
    result=[]
    for row in rows:
        run=runs[row['project']]
        observed=audit_sweep_export(path_for(row['project']),path_for(row['index']),path_for(run['profile']),
                                    row['sweep'],path_for(row['export']),original_project=run['original_project'])
        reference=json.loads(path_for(row['receipt']).read_bytes())
        if (path_for(row['matrix']).resolve()!=Path(observed.pop('stored_file')).resolve()
                or not math.isclose(observed['max_matrix_error'],reference['max_matrix_error'],rel_tol=0,abs_tol=1e-12)
                or any(reference.get(k)!=v for k,v in observed.items() if k!='max_matrix_error')):
            raise ValueError("Stored frequency audit differs from freshly replayed native results")
        result.append(dict(**observed,arm=run['arm'],design=run['design'],sweep=row['sweep'],
                           project=row['project'],touchstone=row['export'],profile=run['profile'],matrix=row['matrix']))
    return dict(method=method['id'],case=case['id'],sweeps=result)
