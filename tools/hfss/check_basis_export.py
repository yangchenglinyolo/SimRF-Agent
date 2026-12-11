"""Audit a native S-parameter sweep against every stored matrix on its output frequency grid."""
import argparse
import hashlib
import json
from pathlib import Path

from rf_agent.hfss_basis_matrices import audit_sweep_export


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('project','index','profile','touchstone'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--sweep',required=True)
    args=cli.parse_args()
    report=audit_sweep_export(args.project,args.index,args.profile,args.sweep,args.touchstone)
    report['sha256']={}
    for path in [args.project,args.index,args.profile,args.touchstone,Path(report['stored_file'])]:
        with path.open('rb') as stream:
            report['sha256'][str(path.resolve())]=hashlib.file_digest(stream,'sha256').hexdigest()
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
