"""Validate archived internal block-wave powers against every state of a native ADS two-port bank."""
import json
import numpy as np
from hub.rag.corpus import NOTICE, digest, path_for
from .ads_board_replay import read_native
from .physical_phase_fraction import paired_angular_fraction


def replay(card, code=None, mhz=None):
    cfg=card["details"]["state_block_power"]
    def resolve(ref):
        p=path_for(ref["path"])
        if digest(p)!=ref["sha256"]:raise ValueError("Changed registered power input")
        return p
    ledger=json.loads(resolve(cfg["ledger"]).read_bytes())
    if ledger["native"]["sha256"]!=cfg["bank"]["sha256"] or ledger["state_file"]["sha256"]!=cfg["states"]["sha256"]:
        raise ValueError("Block ledger is associated with a different ADS sweep")
    raw=read_native(resolve(cfg["bank"]),[resolve(r) for r in cfg["datasets"]])
    with np.load(resolve(cfg["bank"]),allow_pickle=False) as b:
        s=b["matrices"];freq=np.rint(b["frequency_ghz"]*1000).astype(int).tolist()
    with np.load(resolve(cfg["states"]),allow_pickle=False) as b:
        labels=b["columns"].tolist();p=b["forward"]
        np.testing.assert_array_equal(b["frequency_mhz"],freq)
    if len(set(labels))!=len(labels) or p.shape!=s.shape[:3]+(len(labels),) or not np.isfinite(p).all() or p.min()< -1e-8:
        raise ValueError("Invalid state power bank")
    columns={k:p[...,i] for i,k in enumerate(labels)}
    terms=cfg["accepted_blocks"]
    if set(terms)|{"reflected","transmitted",*cfg["child_columns"]}!=set(labels) or len(set(terms))!=len(terms):
        raise ValueError("Unknown power columns or double counting")
    np.testing.assert_allclose(columns["reflected"],abs(s[...,0,0])**2,rtol=0,atol=2e-9)
    np.testing.assert_allclose(columns["transmitted"],abs(s[...,1,0])**2,rtol=0,atol=2e-9)
    total=sum(columns[k] for k in [*terms,"reflected","transmitted"])
    closure=float(abs(1-total).max())
    if closure>1e-8:raise ValueError("1 W closure failed")
    for parent,children in cfg["partitions"].items():
        np.testing.assert_allclose(sum(columns[k] for k in children),columns[parent],atol=1e-9,rtol=0)
    if code is not None and (not isinstance(code,int) or isinstance(code,bool) or not 0<=code<s.shape[1]):
        raise ValueError("Unknown command")
    if mhz is not None and mhz not in freq:raise ValueError("Unknown registered frequency")
    if code is None and mhz is None:
        code,j=np.unravel_index(abs(s[1,...,1,0]).argmin(),s[1,...,1,0].shape)
    elif mhz is None:
        j=int(abs(s[1,code,:,1,0]).argmin())
    else:
        j=freq.index(mhz)
        if code is None:code=int(abs(s[1,:,j,1,0]).argmin())
    code=int(code);j=int(j)
    delta=abs(np.angle(s[0,:,j,1,0]*s[1,code,j,1,0].conj(),deg=True));low=int(np.argmin(delta))
    def row(t,c):return {k:float(vals[t,c,j]) for k,vals in columns.items()}
    return dict(case_id=card["id"],observed=dict(notice=NOTICE,scope="Reopened native ADS files and checked the registered independent internal power-wave calculation on all codes. The 4 complex coefficient comparison was computed by the original bidirectional block solve. The source/copper/radiation interpretation is limited to these registered models.",
        state_points=int(np.prod(s.shape[:3])),raw_readback=raw,max_forward_closure=closure,
        full_matrix_error_registered=ledger["max_abs_error_s"],mhz=freq[j],high_code=code,low_code_same_angle=low,
        actual_phase_error_deg=float(delta[low]),high=row(1,code),low=row(0,low),own_power_fraction_full_circle=paired_angular_fraction(s[:,:,j,1,0]),
        accepted_blocks=terms,partition_children=cfg["partitions"],normalization="Matched 1 W P1 excitation and matched P2"),
        evidence=card["details"]["files"])
