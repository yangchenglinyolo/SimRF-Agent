"""Pinned, single-length four-port matching solve for the queued A_short project."""
import math
from pathlib import Path
import re
import shutil

from phase0.scripts.compute_s4p_metrics import parse_s4p
from tools.hfss import hfss_common as hf
from . import builder

SOURCE = builder.ROOT.parent.parent / 'com/srf/A_stub_scan_20261115/A_stub_scan.aedt'
SOURCE_SHA = '51ef965e75b4f4a28bed4c37d0cfa0271b69580bbff97993e2eb7f858929b10e'
PORTS = {'IN', 'IN1', 'IN2', 'IN3'}


def checked_length(value):
    if type(value) not in (int, float) or value not in [8 + i / 2 for i in range(9)]:
        raise ValueError('Choose a verified stub length from 8 to 12 mm in 0.5 mm steps')
    return float(value)


def matching(path):
    names = re.findall(r'^!\s*Port\[(\d+)\]\s*=\s*(\S+)\s*$', path.read_text(), re.M)
    names = [(i, name.removesuffix(':1')) for i, name in names]
    if sorted(i for i, _ in names) != ['1', '2', '3', '4'] or {name for _, name in names} != PORTS:
        raise ValueError('Unexpected A_short port mapping')
    frequencies, matrices, _ = parse_s4p(path)
    if len(frequencies) != 301 or any(abs(f - (2 + i / 100)) > 1e-8 for i, f in enumerate(frequencies)):
        raise ValueError('Expected the pinned 2-5 GHz sweep at 0.01 GHz spacing')
    center = matrices[140]
    reflection = {name: abs(center[int(i)-1][int(i)-1]) for i, name in names}
    worst = max(reflection, key=reflection.get)
    # JSON null represents infinite return loss for exactly zero reflection.
    losses = {port: -20 * math.log10(mag) if mag else None for port, mag in reflection.items()}
    return {'frequency_ghz': 3.4, 'return_loss_db': losses, 'worst_port': worst,
            'worst_return_loss_db': losses[worst], 'reflection_magnitude': reflection}


def receipt(folder, length):
    model, data = folder / 'match.aedt', folder / 'match.s4p'
    return {'status': 'SOLVED', 'source_model_sha256': SOURCE_SHA, 'stub_length_mm': checked_length(length),
            'model_path': str(model), 'model_sha256': hf.sha256_file(model),
            'touchstone_path': str(data), 'touchstone_sha256': hf.sha256_file(data),
            'convergence': builder._convergence(folder / 'convergence.prop'), 'matching': matching(data)}


def solve(job_id, length, folder):
    length = checked_length(length)
    if not re.fullmatch(r'j_[0-9a-f]{18}', job_id) or folder.name != job_id:
        raise ValueError('Expected a queue-generated job ID')
    work = (builder.WORK / job_id).resolve()
    if not str(work).isascii() or len(str(work)) > 90:
        raise ValueError('Need a short ASCII solve path')
    work.mkdir(parents=True, exist_ok=False)
    model = work / 'match.aedt'
    shutil.copyfile(SOURCE, model)
    if hf.sha256_file(model) != SOURCE_SHA:
        raise ValueError('A_short project fingerprint mismatch')
    from ansys.aedt.core import Hfss
    app = Hfss(project=str(model), design='A2x2_CP', version=hf.AEDT_VERSION, non_graphical=True,
               new_desktop=True, close_on_exit=True)
    try:
        modes = list(app.excitation_names)
        ports = {name.removesuffix(':1') for name in modes}
        if app.design_name != 'A2x2_CP' or len(modes) != 4 or ports != PORTS or 'P_STUB_L' not in app.variable_manager.variables:
            raise ValueError(f'Unexpected A_short inputs: design={app.design_name!r}, excitations={modes!r}, has_stub={"P_STUB_L" in app.variable_manager.variables}')
        app['P_STUB_L'] = f'{length:.1f}mm'
        if not math.isclose(app.get_evaluated_value('P_STUB_L', units='mm'), length, abs_tol=1e-8):
            raise ValueError('HFSS failed to apply the requested stub length')
        setup = app.get_setup('Setup1')
        sweeps = {s.name: s for s in setup.sweeps}
        if set(sweeps) != {'NF_Sweep', 'Sweep1'} or not setup.delete_sweep('NF_Sweep') or list(setup.get_sweep_names()) != ['Sweep1']:
            raise ValueError('Could not isolate the matching sweep')
        if not app.save_project() or not app.validate_full_design(output_dir=str(work), ports=4)[1]:
            raise RuntimeError('A_short native validation failed')
        if not app.analyze_setup('Setup1', cores=4, tasks=1, blocking=True) or not setup.sweeps[0].is_solved:
            raise RuntimeError('HFSS matching sweep did not solve')
        app.export_convergence('Setup1', output_file=str(work / 'convergence.prop'))
        builder._convergence(work / 'convergence.prop')
        hf.export_solved_touchstone(app, work / 'match.s4p', 'Sweep1')
        if not app.save_project():
            raise RuntimeError('Could not save the solved project')
    finally:
        app.release_desktop(close_projects=True, close_desktop=True)
    for name in ('match.aedt', 'match.s4p', 'convergence.prop'):
        shutil.copyfile(work / name, folder / name)
    return receipt(folder, length)
