"""Compare native HFSS two-port exports and identify which discrete points were withheld from the fit."""
import argparse
import hashlib
import json
from pathlib import Path

from rf_agent.hfss_sweep_support import compare_exports


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--project',type=Path,required=True)
    cli.add_argument('--profile',type=Path,required=True)
    cli.add_argument('--index',type=Path,required=True,help='The design .asol under the project results directory')
    cli.add_argument('--fit',nargs=2,metavar=('SWEEP','TOUCHSTONE'),required=True)
    cli.add_argument('--direct',nargs=2,action='append',metavar=('SWEEP','TOUCHSTONE'),required=True)
    args=cli.parse_args()
    runs=[args.fit,*args.direct]
    signals={name:Path(p) for name,p in runs}
    if len(signals)!=len(runs):
        cli.error('Each named sweep must occur only once')
    model=args.project.resolve()
    out=compare_exports(args.profile,args.index,args.fit[0],signals,model.as_posix())
    sources=[model,args.profile,args.index,*signals.values()]
    hashes={}
    for path in sources:
        with path.open('rb') as stream:
            hashes[str(path.resolve())]=hashlib.file_digest(stream,'sha256').hexdigest()
    print(json.dumps(dict(project=str(model),sha256=hashes,**out),indent=2))


if __name__=='__main__':
    main()
