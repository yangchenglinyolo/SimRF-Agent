"""Optional post-processing job for archived, solved native projects."""
import os
from pathlib import Path
import re
import shutil
import tempfile

from .field_sampling import export_samples
from .m1_m4_tools import ROOT, sha256_file, validate_archive_dir_in_runs


def submit(policy, run_id, request_id, **options):
    if policy.readable_runs is not None:
        raise ValueError('Field export writes a new archive; unavailable in frozen scopes')
    return 'field_export', dict(run_id=run_id, **options)


def execute(job_id, run_id, **options):
    if not all(re.fullmatch(r'j_[0-9a-f]{18}', name) for name in (run_id, job_id)):
        raise ValueError('Expected native job IDs')
    base = Path(os.environ.get('RF_SOLVER_WORK_DIR') or 'C:/hfss_work/rfa').resolve()
    src = (base/run_id).resolve()
    archived = validate_archive_dir_in_runs(ROOT/'runs/rf_agent'/run_id)
    if src.parent != base or not str(base).isascii() or len(str(base)) > 120:
        raise ValueError('Expected a short ASCII solver root')
    models = list(archived.glob('*.aedt'))
    traces = [p for p in archived.glob('*.s*p') if re.fullmatch(r'\.s\d+p',p.suffix,re.I) and 'acceptance' not in p.stem]
    if len(models) != 1 or len(traces) != 1:
        raise ValueError('Expected one native model and broadband Touchstone')
    model, trace = models[0], traces[0]
    cache = src/(model.name+'results')
    if not cache.is_dir() or cache.resolve().parent != src:
        raise ValueError('Saved fields unavailable; no solve submitted')
    for p in (model, trace):
        if p.resolve().parent != archived or (src/p.name).resolve().parent != src or sha256_file(p) != sha256_file(src/p.name):
            raise ValueError('Solver and archive files differ')
    from ansys.aedt.core import Hfss
    dest = validate_archive_dir_in_runs(ROOT/'runs/rf_agent'/job_id)
    with tempfile.TemporaryDirectory(dir=base, prefix='fields_') as tmp:
        work = Path(tmp)
        for p in (model, trace):
            shutil.copy2(p, work/p.name)
        shutil.copytree(cache, work/cache.name, symlinks=True)
        previous_tmp = os.environ.get('RF_FIELD_TMP')
        app = Hfss(project=str(work/model.name), version='2026.1', new_desktop=True,
                   non_graphical=True, close_on_exit=True)
        try:
            names = app.excitation_names
            if options['excitation'] not in names:
                raise ValueError('Choose a port from the saved design')
            sources = {n: ('1W' if n == options['excitation'] else '0W', '0deg') for n in names}
            if not app.edit_sources(sources, include_port_post_processing=False):
                raise ValueError('Could not set post-processing excitation on copy')
            os.environ['RF_FIELD_TMP'] = tmp
            result = export_samples(app, work, model=model.name, touchstone=trace.name,
                                    termination='matched', normalization='1W incident, 0deg', **options)
        finally:
            if previous_tmp is None:
                os.environ.pop('RF_FIELD_TMP', None)
            else:
                os.environ['RF_FIELD_TMP'] = previous_tmp
            app.release_desktop(close_projects=True, close_desktop=True)
        dest.mkdir()
        for p in (model, trace, result):
            shutil.copy2(p, dest/p.name)
    return dict(status='completed', archive_dir=str(dest), source_run=run_id,
                field_sha256=sha256_file(dest/result.name), solves_used=0)
