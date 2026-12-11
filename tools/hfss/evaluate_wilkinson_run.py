"""Evaluate a completed v3 HFSS run with strict evidence and independent metrics."""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from tools.hfss.hfss_evidence import acceptance_data, atomic_json, require_convergence
from emdesignarena.metrics import Dataset,SPoint,evaluate_task
from validation import independent_sparam_checker as independent


def evaluate(run:Path):
    run=Path(run)
    try:
        task=json.loads((run/'task_card.json').read_text(encoding='utf-8'))
        summary=json.loads((run/'run_summary.json').read_text(encoding='utf-8'))
        variables=json.loads((run/'design_variables.json').read_text(encoding='utf-8'))
        job=json.loads((run/'job.json').read_text(encoding='utf-8'))
        task_hash=hashlib.sha256((run/'task_card.json').read_bytes()).hexdigest()
        if task_hash!=job['task_card_sha256']:
            raise ValueError('frozen task bytes changed')
        if variables['actual_design_hash']!=job['design_hash']:
            raise ValueError('actual geometry differs from submitted design')
        if variables['model_revision']!='solid_copper_v3':
            raise ValueError('expected v3 solid copper')
        convergence=require_convergence(run/'convergence.prop')
        convergence_text=(run/'convergence.prop').read_text(encoding='utf-8')
        convergence['completed_passes']=int(re.search(r'(?m)^Completed\s*:\s*(\d+)',convergence_text)[1])
        convergence['final_delta_s']=float(re.search(r'(?m)^Current\s*:\s*([\d.eE+-]+)',convergence_text)[1])
        freq,s=acceptance_data(run,'divider_3p5_baseline',3)
        ds=Dataset([SPoint(float(f),tuple(tuple(row) for row in m)) for f,m in zip(freq,s)],3,source='hfss')
        main=evaluate_task(task,ds).to_dict()

        # Parse the ORIGINAL two files again using the independent parser. Keep
        # the derived merge explicitly separate from original solver exports.
        data=[]
        for name in ('divider_3p5_baseline.s3p','divider_3p5_baseline_acceptance.s3p'):
            parsed=independent.parse_touchstone(run/name,expected_ports=3)
            data.append(parsed)
        merged={round(f,10):(f,m) for d in data for f,m in zip(d.freqs,d.matrices)}
        check_dir=run/'independent_crosscheck';check_dir.mkdir(exist_ok=True)
        name=independent.ARTIFACT_NAMES[task['task_id']][1]
        lines=['! Derived from original wide + discrete sweeps; discrete wins duplicates.','# GHZ S RI R 50']
        for key in sorted(merged):
            f,m=merged[key]
            lines.append(f'{f:.12g} '+' '.join(f'{z.real:.17g} {z.imag:.17g}' for row in m for z in row))
        (check_dir/name).write_text('\n'.join(lines)+'\n',encoding='utf-8')
        other=independent.evaluate_divider(task,check_dir)
        atomic_json(run/'independent_evaluation.json',other)
        deltas={m['metric']:abs(m['value']-other['metrics'][m['metric']]['value'])
                for m in main['metrics'] if isinstance(m['value'],(int,float)) and isinstance(other['metrics'].get(m['metric'],{}).get('value'),(int,float))}
        agrees=main['status']==other['status'] and all(v<=1e-8 for v in deltas.values())
        singular=np.linalg.svd(s,compute_uv=False)
        physical={'max_singular_value':float(singular.max()),
                  'max_reciprocity_error':float(np.abs(s-np.swapaxes(s,1,2)).max()),
                  'passivity_numerical_tolerance':.005,'reciprocity_numerical_tolerance':.001}
        physical_ok=physical['max_singular_value']<=1.005 and physical['max_reciprocity_error']<=.001
        status='INVALID' if not agrees or not physical_ok or main['status']=='INVALID' else 'VALID_'+main['status']
        magnitude=20*np.log10(np.maximum(abs(s),1e-15))
        band=(freq>=3.325-1e-9)&(freq<=3.675+1e-9)
        center=int(np.argmin(abs(freq-3.5)))
        details={'center_GHz':float(freq[center]),'center_s_db':magnitude[center].tolist(),
                 'band_points':int(band.sum()),'combined_points':len(freq),
                 'wide_points':len(data[0].freqs),'discrete_points':len(data[1].freqs),
                 'fbw_edge_limited':bool(min(-magnitude[0,p,p] for p in range(3))>=10 or
                                         min(-magnitude[-1,p,p] for p in range(3))>=10)}
        result={'status':status,'validity':'PASS' if status!='INVALID' else 'FAIL',
                'performance':main['status'],'model_revision':'solid_copper_v3',
                'design_hash':job['design_hash'],'task_card_sha256':task_hash,
                'convergence':convergence,'physical_checks':physical,
                'independent_agreement':agrees,'independent_metric_deltas':deltas,
                'task_result':main,'details':details,
                'raw_data_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in run.glob('*.s3p')}}
        archive_path=run/'archive_verification.json'
        if archive_path.exists():
            archive=json.loads(archive_path.read_text(encoding='utf-8'))
            if not archive['all_native_results_match'] or not archive['project_matches_summary']:
                raise ValueError('native archive integrity verification failed')
            result['archive']={'verified':True,'native_files':archive['files'],
                               'native_bytes':archive['total_bytes']}
        atomic_json(run/'evaluation.json',result)
        write_report(run,result)
        plot(run,freq,magnitude,s,result)
        return result
    except Exception as exc:
        result={'status':'INVALID','reason':f'{type(exc).__name__}: {exc}'}
        atomic_json(run/'evaluation.json',result)
        return result


def write_report(run,result):
    lines=['# Wilkinson solid_copper_v3 全波重求解','',f"状态：**{result['status']}**。仅为 50 Ω 集总参考面下的 HFSS 数值结论，未实测。",'',
           '实体铜 35 µm；RO4350B h=0.762 mm、Dk=3.66、tanD=0.0037；线宽 1.7/0.9 mm。',
           '2.5–4.5 GHz 401 点插值宽扫 + 3.325–3.675 GHz 51 点离散验收；合并同频点以离散优先。','',
           f"收敛：{json.dumps(result['convergence'],ensure_ascii=False)}。独立复核一致：{result['independent_agreement']}。",'',
           '| 指标 | 数值 | 门限 | 角色 | 判定 |','|---|---:|---:|---|---|']
    for m in result['task_result']['metrics']:
        value=f"{m['value']:.6g}" if isinstance(m['value'],(int,float)) else str(m['value'])
        lines.append(f"| {m['metric']} | {value} | {m['limit']} | {m['role']} | {m['status']} |")
    lines+=['',f"最大奇异值：{result['physical_checks']['max_singular_value']:.8g}；最大互易误差：{result['physical_checks']['max_reciprocity_error']:.8g}。",'',
            '![HFSS 全波曲线](results.png)','',
            '工程：`divider_3p5_baseline.aedt` + `.aedtresults`。原始数据、收敛、求解剖面和完整输入哈希保留在同目录。',
            '本结果不代表其他器件或四类 benchmark 整体通过；没有厂家叠层确认、连接器、封装电阻寄生及硬件测量。','']
    if result['details']['fbw_edge_limited']:
        lines+=['带宽说明：RL 判据在扫频边界仍成立；表中的 FBW 是已证明的下界（≥57.1429%），不是已找到两侧交叉点的最终带宽。','']
    if result.get('archive'):
        lines+=[f"原生结果归档：{result['archive']['native_files']} 个文件逐项哈希匹配，共 {result['archive']['native_bytes']} 字节；工程哈希匹配求解摘要。",'']
    (run/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')


def plot(run,freq,db,s,result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,2,figsize=(12,8),sharex=True)
    for p in range(3):axs[0,0].plot(freq,db[:,p,p],label=f'S{p+1}{p+1}')
    for p in (1,2):axs[0,1].plot(freq,db[:,p,0],label=f'S{p+1}1')
    axs[1,0].plot(freq,db[:,1,2],label='S23')
    axs[1,0].plot(freq,db[:,2,1],label='S32',ls='--')
    phase=np.degrees(np.angle(s[:,1,0]/s[:,2,0]))
    axs[1,1].plot(freq,phase,label='output phase difference')
    for ax,title in zip(axs.flat,('Port reflection (dB)','Transmission (dB)','Output isolation (dB)','Phase imbalance (deg)')):
        ax.set_title(title);ax.axvspan(3.325,3.675,color='green',alpha=.08);ax.grid(alpha=.3);ax.legend()
    axs[0,0].axhline(-10,color='red',ls='--');axs[1,0].axhline(-15,color='red',ls='--')
    for ax in axs[-1]:ax.set_xlabel('Frequency (GHz)')
    fig.suptitle('HFSS 2026.1 / solid_copper_v3 / '+result['status'])
    fig.tight_layout();fig.savefig(run/'results.png',dpi=170);plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run',type=Path)
    result=evaluate(parser.parse_args().run)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    raise SystemExit(1 if result['status']=='INVALID' else 0)
