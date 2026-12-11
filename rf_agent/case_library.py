"""Publish verified RF-Agent jobs as searchable L3 historical cases."""
from __future__ import annotations

import argparse
from contextlib import closing, contextmanager
import hashlib
import json
from pathlib import Path
import time

from hub.rag import rag
from . import jobs

SUPPORTED = {'build', 'repair', 'standalone', 'design', *jobs.NATIVE_DEVICE_JOBS}


def _relative(path):
    return Path(path).resolve(strict=True).relative_to(jobs.builder.ROOT).as_posix()


def _write(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_bytes(data)
    temp.replace(path)


def _json(data):
    return (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf8')


@contextmanager
def _catalog_lock():
    for _ in range(120):
        with jobs._worker_lock(rag.HERE) as owner:
            if owner:
                yield
                return
        time.sleep(.25)
    raise TimeoutError('RF case catalog is busy')


def learn(job):
    """Recheck archived evidence and publish, without solving or changing job verdicts."""
    if job['state'] != 'completed' or job['kind'] not in SUPPORTED:
        return {'status': 'skipped', 'reason': 'No completed supported solve'}
    from .capabilities import _job_output
    result = _job_output(job)
    if result.get('all_constraints_passed') is not True or result.get('delivery_passed') is False:
        return {'status': 'skipped', 'reason': 'Acceptance did not pass'}
    device = job['kind'] if job['kind'] in jobs.NATIVE_DEVICE_JOBS else 'branchline'
    run_id = result['run_id']
    if not jobs.builder.SAFE_NAME.fullmatch(run_id):
        raise ValueError('Invalid archive run identifier')
    model = Path(result['model'] if device != 'branchline' else result['evidence']['model_path'])
    trace = Path(result['touchstone'] if device != 'branchline' else result['evidence']['touchstone_path'])
    convergence = model.parent / 'convergence.prop'
    convergence_readings = jobs.builder._convergence(convergence)
    if trace.parent.resolve() != model.parent.resolve():
        raise ValueError('Model and Touchstone must belong to the same run')
    evidence = [model, trace, convergence, Path(job['result_path'])]
    for name in ('evidence.json', 'geometry_ir.json', 'preflight.json', 'protocol.json', 'metrics.json', 'run_summary.json'):
        item = model.parent / name
        if item.is_file():
            evidence.append(item)
    report_path = result.get('model_audit', {}).get('report_path')
    if report_path:
        evidence.append(Path(report_path))
    raw = json.loads(Path(job['result_path']).read_bytes())
    trajectory_path = result.get('trajectory_path') or raw.get('trajectory_path')
    if trajectory_path:
        evidence.append(Path(trajectory_path))
    paths = list(dict.fromkeys(_relative(item) for item in evidence))
    case_id = f'rf-case-{device}-{run_id}'.lower()
    destination = rag.HERE / 'episodes' / f'{case_id}.json'
    decisions = result.get('decisions', [])
    if not decisions and trajectory_path and device == 'branchline':
        journal = json.loads(Path(trajectory_path).read_bytes())
        decisions = [dict(proposal=event['proposal'], decision=event['comparison']['decision'],
                          parent_run=event['parent_run'], candidate_run=event['run_id'])
                     for event in journal['events']]
    changes = []
    for step in decisions:
        p = step['proposal']
        changes.append(f"{p['parameter']} {p['old_mm']}→{p['new_mm']} mm（{step['decision']}）")
    summary = f'{device} HFSS 工程 {run_id} 通过原任务的样点验收和自适应收敛。'
    if changes:
        summary += '存档修正对照：' + '、'.join(changes[:8]) + '。'
    card = dict(id=case_id, layer='L3', kind='verified_run', status='published',
                title=f'{device} HFSS 已验收案例 {run_id}', summary=summary,
                tags=f'{device} {run_id} HFSS 设计案例 受控修正 ' + ' '.join(changes[:8]),
                source=_relative(job['result_path']), locator='最终通过的 Run ID、原始验收结果与修正记录',
                details=dict(scope='按原任务的端口、频带、参考面和求解设置复用。历史修正需要在新任务中复验。',
                             project=_relative(model), exports=[_relative(trace)], files=paths,
                             run_id=run_id, device=device, job_id=job['id'], convergence=convergence_readings,
                             decisions=decisions, evidence_sha256={path: rag.digest(jobs.builder.ROOT / path)
                                                                  for path in paths}))
    with _catalog_lock():
        old = rag.LOCK.read_bytes()
        pinned = json.loads(old)
        # Validate only the previously indexed sources plus the new episode. Never re-pin unrelated changes.
        if rag.fingerprint(rag.cards()) != pinned:
            raise ValueError('Existing case catalog sources changed; verify before publishing')
        if destination.exists():
            existing = json.loads(destination.read_bytes())
            if existing['details']['project'] != card['details']['project'] or any(
                    existing['details']['evidence_sha256'].get(path) != card['details']['evidence_sha256'][path]
                    for path in (card['details']['project'], *card['details']['exports'])):
                raise ValueError('Case identifier already refers to different evidence')
            return {'status': 'already_published', 'case_id': case_id}
        _write(destination, _json(card))
        try:
            updated = rag.fingerprint(rag.cards())
            if any(updated.get(path) != digest for path, digest in pinned.items()):
                raise ValueError('An existing source changed during publication')
            _write(rag.LOCK, _json(updated))
            rag.build()
        except Exception:
            destination.unlink(missing_ok=True)
            _write(rag.LOCK, old)
            raise
    return {'status': 'published', 'case_id': case_id}


def find(query, limit=5, topic=None):
    with closing(rag.connect()) as db:
        hits = rag.search(db, query, layer='L3', limit=limit, topic=topic)
    return {'cases': [{k: card[k] for k in ('id', 'title', 'summary', 'source', 'locator', 'kind', 'revision')}
                      for card in hits]}


def get(case_id, *, include_methods=False):
    with closing(rag.connect()) as db:
        row = db.execute("SELECT payload FROM cards WHERE id=? AND status='published' AND "
                         "(layer='L3' OR (? AND layer='L2' AND kind='method'))", (case_id,include_methods)).fetchone()
    if row is None:
        raise ValueError('Unknown published case')
    case = json.loads(row[0])
    if include_methods and case['layer']=='L2':
        pinned=json.loads(rag.LOCK.read_bytes())
        names=rag.sources(case)
        if any(name not in pinned for name in names) or pinned[case['source']]!=case.get('source_sha256'):
            raise ValueError('Method source differs from its catalog entry')
        evidence={name:pinned[name] for name in names}
        snapshot={key:value for key,value in case.items() if key!='revision'}
        revision=hashlib.sha256(rag.dump([snapshot,evidence]).encode()).hexdigest()
        if revision!=case['revision']:
            raise ValueError('Method evidence differs from its indexed revision')
        case['file_sha256']=evidence
    if any(rag.digest(jobs.builder.ROOT / name) != digest
           for name, digest in case.get('file_sha256', {}).items()):
        raise ValueError('Case evidence no longer matches its indexed fingerprints')
    return {'case': case}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='action', required=True)
    sub.add_parser('learn').add_argument('job_id')
    sub.add_parser('get').add_argument('case_id')
    sub.add_parser('find').add_argument('query')
    args = cli.parse_args()
    if args.action == 'learn':
        job = jobs.get_job(args.job_id)
        if job is None:
            cli.error('Unknown job ID')
        result = learn(job)
    elif args.action == 'get':
        result = get(args.case_id)
    else:
        result = find(args.query)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
