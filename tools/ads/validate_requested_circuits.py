"""Run fresh ADS schematic-exported netlists, export Touchstone and plots."""
import argparse, json, math, re, subprocess, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def run(root,cell,ports,spot=False):
    manifest=json.loads((root/'design_manifest.json').read_text('utf-8'))
    net=(root/f'{cell}.net').read_text('utf-8')
    label=cell+('_spot' if spot else '')
    if spot:
        f1,f2=manifest['f1_GHz'],manifest['f2_GHz']
        net=re.sub(r'SweepPlan: SP1_stim Start=[^\n]+',f'SweepPlan: SP1_stim Start={f1:.14g} GHz Stop={f2:.14g} GHz Step={f2-f1:.14g} GHz',net)
    netpath=root/f'{label}_simulation.net';netpath.write_text(net,'utf-8')
    spec={'netlist_path':str(netpath),'output_dir':str(root/f'{label}_simulation'),'result_path':str(root/f'{label}_result.json'),'ports':ports}
    specpath=root/f'{label}_spec.json';specpath.write_text(json.dumps(spec),'utf-8')
    proc=subprocess.run([sys.executable,str(Path(__file__).with_name('_ads_runner.py')),str(specpath)],capture_output=True,text=True,encoding='utf-8',errors='replace')
    (root/f'{label}_solver.log').write_text(proc.stdout+'\n'+proc.stderr,'utf-8')
    if proc.returncode: raise RuntimeError(proc.stderr)
    result=json.loads(Path(spec['result_path']).read_text('utf-8'))
    if result['status']!='OK': raise RuntimeError(result)
    freq=np.asarray(result['freq_GHz']);raw=np.asarray(result['s']);s=np.moveaxis(raw[:,:,:,0]+1j*raw[:,:,:,1],2,0)
    if s.shape!=(len(freq),ports,ports) or not np.isfinite(s).all(): raise RuntimeError('Invalid matrix')
    if not np.allclose(result['port_z_ohm'],50): raise RuntimeError('Not 50 ohm')
    path=root/f'{label}.s{ports}p'
    with path.open('w',encoding='ascii') as stream:
        stream.write('! ADS 2026 ideal transmission-line schematic simulation\n# GHZ S RI R 50\n')
        for f,matrix in zip(freq,s):
            if ports==2:
                pairs=[matrix[i,j] for j in range(ports) for i in range(ports)]
                stream.write(f'{f:.14g} '+' '.join(f'{z.real:.14g} {z.imag:.14g}' for z in pairs)+'\n')
            else:
                for i,row in enumerate(matrix):
                    stream.write((f'{f:.14g} ' if i==0 else '  ')+' '.join(f'{z.real:.14g} {z.imag:.14g}' for z in row)+'\n')
    return freq,s

def db(z): return 20*np.log10(np.maximum(np.abs(z),1e-15))
def main():
    parser=argparse.ArgumentParser();parser.add_argument('workspace',type=Path);args=parser.parse_args()
    root=args.workspace.resolve();m=json.loads((root/'design_manifest.json').read_text('utf-8'))
    report={'model':'ideal TLIN/R, schematic-exported netlist','PCB_validated':False,'EM_validated':False}
    if m['kind']=='divider':
        f,s=run(root,'wilkinson_1to4',5)
        index=int(np.argmin(abs(f-m['f1_GHz'])))
        band=(f>=.95*m['f1_GHz'])&(f<=1.05*m['f1_GHz'])
        pairs=[(i,j) for i in range(1,5) for j in range(i+1,5)]
        report['center']={'GHz':float(f[index]),'output_transmission_db':db(s[index,1:,0]).tolist(),'return_loss_min_db':float(-db(np.diag(s[index])).max()),'isolation_min_db':float(min(-db(s[index,i,j]) for i,j in pairs))}
        phase=np.angle(s[:,1:,0],deg=True)
        spread=np.max([abs((phase[:,i]-phase[:,j]+180)%360-180) for i in range(4) for j in range(i+1,4)],axis=0)
        report['band_10percent']={'GHz':[.95*m['f1_GHz'],1.05*m['f1_GHz']],'excess_loss_max_db':float(np.max(-db(s[band,1:,0])-10*math.log10(4))),'return_loss_min_db':float(min(np.min(-db(s[band,i,i])) for i in range(5))),'isolation_min_db':float(min(np.min(-db(s[band,i,j])) for i,j in pairs)),'amplitude_spread_max_db':float(np.max(np.ptp(db(s[band,1:,0]),axis=1))),'phase_spread_max_deg':float(np.max(spread[band]))}
        fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True)
        for i in range(1,5): axes[0].plot(f,db(s[:,i,0]),label=f'S{i+1}1')
        for i in range(5): axes[1].plot(f,db(s[:,i,i]),label=f'S{i+1}{i+1}')
        axes[0].set_ylabel('Transmission (dB)');axes[1].set_ylabel('Reflection (dB)')
    else:
        f,ref=run(root,'phase_reference',2);f2,shift=run(root,'phase_shifted',2)
        if not np.allclose(f,f2): raise RuntimeError('Grid mismatch')
        spotf,spotref=run(root,'phase_reference',2,True);spotf2,spotshift=run(root,'phase_shifted',2,True)
        if not np.allclose(spotf,[m['f1_GHz'],m['f2_GHz']]): raise RuntimeError('Missing exact targets')
        delta=np.angle(shift[:,1,0]/ref[:,1,0],deg=True)
        report['target_points']=[]
        for k,target in enumerate(m['targets_deg']):
            actual=float(np.angle(spotshift[k,1,0]/spotref[k,1,0],deg=True))
            report['target_points'].append({'GHz':float(spotf[k]),'target_deg':target,'actual_deg':actual,'wrapped_error_deg':(actual-target+180)%360-180,'IL_shifted_db':float(-db(spotshift[k,1,0])),'return_loss_shifted_min_db':float(min(-db(spotshift[k,0,0]),-db(spotshift[k,1,1])))})
        report['switch_model']='Separate ideal reference and shifted states; RF switch not included'
        fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True)
        delta[np.r_[False,np.abs(np.diff(delta))>180]]=np.nan
        axes[0].plot(f,delta,label='phase(shifted/reference)');axes[0].set_ylabel('Differential phase (deg)')
        axes[0].scatter(spotf,[p['actual_deg'] for p in report['target_points']],color='red',zorder=4,label='exact target frequencies')
        axes[1].scatter(spotf,db(spotshift[:,1,0]),color='red',zorder=4,label='exact target S21')
        for ax in axes:
            for freq in spotf: ax.axvline(freq,color='grey',ls=':',alpha=.6)
        axes[1].plot(f,db(shift[:,1,0]),label='shifted S21');axes[1].plot(f,db(shift[:,0,0]),label='shifted S11');axes[1].plot(f,db(ref[:,1,0]),label='reference S21');axes[1].set_ylabel('Magnitude (dB)');s=shift
    report['max_singular_value']=float(np.linalg.svd(s,compute_uv=False).max())
    report['reciprocity_max_error']=float(np.abs(s-np.swapaxes(s,1,2)).max())
    for ax in axes: ax.grid(alpha=.25);ax.legend();ax.set_ylim(bottom=-80) if m['kind']=='divider' or ax is axes[1] else None
    if m['kind']=='divider': axes[0].set_ylim(-7.5,-5.5)
    axes[-1].set_xlabel('Frequency (GHz)');fig.suptitle('ADS ideal-circuit prototype / '+m['kind']);fig.tight_layout();fig.savefig(root/'performance.png',dpi=160);plt.close(fig)
    (root/'validation_summary.json').write_text(json.dumps(report,indent=2),'utf-8');print(json.dumps(report))
if __name__=='__main__':main()
