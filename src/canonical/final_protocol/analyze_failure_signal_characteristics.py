"""Phase 4A: descriptive signal associations, not causal verification. CPU only."""
import argparse, itertools, json, sys, traceback
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import stft
from scipy.stats import rankdata
from inference_reproduction_and_sensitivity import METHODS, SEEDS, LOADS, CLASSES, SUBSETS, PAIRS, KEY, require, sha, save, exact_keys
from analyze_final_confusion_and_error_shifts import load_inputs

FS=48000; N=1024
BANDS=[(0,500),(500,1000),(1000,2000),(2000,5000),(5000,10000),(10000,24000)]
MIN_N=5
ID=['test_load','sample_index']
FOCUS=['Ball_014','IR_014','OR_014']

def divide(a,b):
    return np.divide(a,b,out=np.full(np.broadcast(a,b).shape,np.nan),where=b>0)

def features(x):
    x=np.asarray(x,dtype=np.float64); mu=x.mean(1); ac=x-mu[:,None]; sd=np.sqrt(np.mean(ac**2,1)); rms=np.sqrt(np.mean(x*x,1)); peak=np.max(np.abs(ac),1)
    p=np.abs(np.fft.rfft(ac,axis=1))**2; p[:,1:-1]*=2; p[:,0]=0
    total=p.sum(1); q=divide(p,total[:,None]); f=np.fft.rfftfreq(N,1/FS)
    logq=np.zeros_like(q); np.log(q,out=logq,where=q>0)
    d=dict(mean=mu,abs_mean=np.abs(mu),rms=rms,ac_rms=sd,std=sd,peak_abs_raw=np.max(np.abs(x),1),peak_abs_ac=peak,peak_to_peak=np.ptp(x,axis=1),kurtosis_pearson=divide(np.mean(ac**4,1),sd**4),crest_factor_ac=divide(peak,sd),impulse_factor_ac=divide(peak,np.mean(np.abs(ac),1)),dc_energy_ratio=divide(mu**2,rms**2),spectral_centroid_hz=np.sum(q*f,axis=1),spectral_entropy_norm=-np.sum(q*logq,axis=1)/np.log(len(f)-1))
    for lo,hi in BANDS:
        mask=(f>=lo)&((f<=hi) if hi==FS/2 else (f<hi)); d[f'ac_energy_{lo}_{hi}_hz']=divide(p[:,mask].sum(1),total)
    return pd.DataFrame(d),q

def stats(a):
    a=np.asarray(a,float); a=a[np.isfinite(a)]
    return (len(a),*np.quantile(a,[.25,.5,.75])) if len(a) else (0,np.nan,np.nan,np.nan)

def compare_groups(g,fa,fb,cols,ident):
    for col in cols:
        a=g.loc[fa,col].to_numpy(float); b=g.loc[fb,col].to_numpy(float); a=a[np.isfinite(a)]; b=b[np.isfinite(b)]
        na,qa,ma,ra=stats(a); nb,qb,mb,rb=stats(b)
        # P(B>A)-P(B<A), ties count zero; descriptive, no p-value.
        delta=np.nan
        if min(na,nb)>=MIN_N:
            a=np.sort(a); delta=float((np.searchsorted(a,b,'left')- (na-np.searchsorted(a,b,'right'))).sum()/(na*nb))
        yield dict(**ident,feature=col,n_a=na,n_b=nb,q25_a=qa,median_a=ma,q75_a=ra,q25_b=qb,median_b=mb,q75_b=rb,median_b_minus_a=mb-ma if min(na,nb)>=MIN_N else np.nan,cliffs_delta_b_vs_a=delta,status='DESCRIPTIVE' if min(na,nb)>=MIN_N else 'LOW_SUPPORT')

def rho(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float); z=np.isfinite(a)&np.isfinite(b); a=a[z]; b=b[z]
    if len(a)<MIN_N or np.ptp(a)==0 or np.ptp(b)==0: return len(a),np.nan
    return len(a),float(np.corrcoef(rankdata(a),rankdata(b))[0,1])

def validate(root,phase):
    require((phase/'summary.txt').read_text().splitlines()[0]=='PHASE3_PASS','Phase 3 not passed')
    cfg=json.loads((phase/'config.json').read_text()); src=Path(cfg['phase1c']); data,preds,checks,manifest=load_inputs(root,src)
    for d in [phase,Path(cfg['phase2'])]:
        old=pd.read_csv(d/'prediction_manifest.csv'); cols=KEY+['sha256']; pd.testing.assert_frame_equal(old[cols].sort_values(KEY).reset_index(drop=True),manifest[cols].sort_values(KEY).reset_index(drop=True))
    prof=pd.read_csv(phase/'sample_failure_profiles.csv'); pair=pd.read_csv(phase/'paired_sample_profiles.csv')
    exact_keys(prof,['method',*ID],[(m,l,i) for m in METHODS for l in LOADS for i in range(len(data[l]['y']))],'sample profiles')
    exact_keys(pair,['before','after',*ID],[(a,b,l,i) for a,b in PAIRS for l in LOADS for i in range(len(data[l]['y']))],'paired profiles')
    for l,d in data.items():
        y=d['y']; names=np.array(CLASSES)[y]; ix=np.arange(len(y)); E={}
        for m in METHODS:
            g=prof[(prof.method==m)&(prof.test_load==l)].sort_values('sample_index'); p=np.stack([preds[m,s,l] for s in SEEDS]); E[m]=(p!=y).sum(0)
            for col,v in [('source_file',d['sources']),('window_start',d['starts']),('true_class',names),('error_count',E[m])]+[(f'pred_seed_{s}',np.array(CLASSES)[p[j]]) for j,s in enumerate(SEEDS)]+[(f'in_{t}',np.isin(ix,d['indices'][t])) for t in SUBSETS]: require(np.array_equal(g[col],v),f'Profile mismatch {m} L{l} {col}')
        for a,b in PAIRS:
            g=pair[(pair.before==a)&(pair.after==b)&(pair.test_load==l)].sort_values('sample_index')
            for col,v in [('source_file',d['sources']),('window_start',d['starts']),('true_class',names),('before_error_count',E[a]),('after_error_count',E[b])]+[(f'in_{t}',np.isin(ix,d['indices'][t])) for t in SUBSETS]: require(np.array_equal(g[col],v),f'Pair mismatch {a} {b} L{l} {col}')
    prov=Path(json.loads((src/'config.json').read_text())['provenance']); rec=pd.read_csv(prov/'recording_provenance.csv'); signals={}; windows={}; rows=[]
    for l,d in data.items():
        with np.load(d['path'],allow_pickle=False) as z: x=z['data'].reshape(-1,N)
        windows[l]=x
        for _,r in rec[rec.load==l].iterrows():
            path=Path(r.local_path); require(sha(path)==r.local_sha256,f'MAT hash mismatch {path}'); sig=loadmat(path)[r.local_de_key].reshape(-1); require(len(sig)==r.signal_length and np.isfinite(sig).all(),f'MAT invalid {path}')
            idx=np.flatnonzero(d['sources']==r.source_file); starts=d['starts'][idx]; require(np.array_equal(x[idx],sig.astype(np.float32)[starts[:,None]+np.arange(N)]),f'Window mismatch {path}'); signals[l,r.source_file]=sig
            rows.append(dict(test_load=l,source_file=r.source_file,sha256=r.local_sha256,n_windows=len(idx),status='PASS'))
    return data,prof,pair,windows,signals,pd.DataFrame(rows),manifest

def analyze(data,prof,pair,windows,out,plots):
    frames=[]; spectra={}; cols=None
    for l,x in windows.items():
        f,q=features(x); cols=list(f.columns); spectra[l]=q; d=data[l]; f['test_load']=l; f['sample_index']=np.arange(len(x)); f['source_file']=d['sources']; f['true_class']=np.array(CLASSES)[d['y']]; f['window_start']=d['starts']; f['time_s']=d['starts']/FS; f['time_bin']=0
        for _,g in f.groupby('source_file'):
            start=g.window_start; f.loc[g.index,'time_bin']=np.minimum(9,(start-start.min())*10//(start.max()-start.min()+N))
        frames.append(f)
    feat=pd.concat(frames,ignore_index=True); require(len(feat)==18400,'Feature count mismatch'); save(feat,out/'signal_features.csv')
    extra=feat[ID+['time_bin','time_s']+cols]; p=prof.merge(extra,on=ID,validate='many_to_one'); pp=pair.merge(extra,on=ID,validate='many_to_one')
    rows=[]; correlations=[]; temporal=[]; paired=[]; support=[]
    keys=['method','test_load','true_class','source_file']; pkeys=['before','after','test_load','true_class','source_file']
    for t in SUBSETS:
        for k,g in p[p['in_'+t]].groupby(keys):
            ident=dict(zip(keys,k),subset=t); e=g.error_count
            for threshold in [4,5]:
                rows.extend(compare_groups(g,e==0,e>=threshold,cols,dict(**ident,comparison=f'0_vs_{threshold}plus')))
            for c in cols:
                n,r=rho(g[c],e); _,rt=rho(g[c],g.time_s); correlations.append(dict(**ident,feature=c,n=n,spearman_error=r,spearman_time=rt))
            for b,h in g.groupby('time_bin'):
                for c in cols:
                    n,q1,med,q3=stats(h[c]); temporal.append(dict(**ident,time_bin=b,feature=c,n=n,support=len(h),median=med,q25=q1,q75=q3,mean_error_pct=20*h.error_count.mean()))
        for k,g in pp[pp['in_'+t]].groupby(pkeys):
            ident=dict(zip(pkeys,k),subset=t); a=g.before_error_count; b=g.after_error_count
            groups={'both_correct':(a==0)&(b==0),'stable_fixed':(a==5)&(b==0),'stable_new':(a==0)&(b==5),'both_wrong':(a==5)&(b==5)}
            support.append(dict(**ident,**{name:int(mask.sum()) for name,mask in groups.items()},other_n=int((~np.logical_or.reduce(list(groups.values()))).sum())))
            for name in ['stable_fixed','stable_new','both_wrong']:
                paired.extend(compare_groups(g,groups['both_correct'],groups[name],cols,dict(**ident,comparison='both_correct_vs_'+name)))
    for name,r in [('within_recording_comparisons',rows),('feature_error_correlations',correlations),('time_bin_features',temporal),('paired_signal_comparisons',paired),('paired_group_support',support)]: save(pd.DataFrame(r),out/(name+'.csv'))
    if plots:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        folder=out/'plots'; folder.mkdir(); examples=[]
        # Focus plots only; full numerical results above. No averaging of phase-unaligned waveforms.
        for t in SUBSETS:
            for c in FOCUS:
                g=pp[(pp.before=='fft_only_dc')&(pp.after=='raw_fft_dc')&(pp.test_load==0)&(pp.true_class==c)&pp['in_'+t]].sort_values('window_start'); a=g.before_error_count; b=g.after_error_count
                masks={'both correct':(a==0)&(b==0),'stable fixed':(a==5)&(b==0),'stable new':(a==0)&(b==5),'both wrong':(a==5)&(b==5)}
                fig,axes=plt.subplots(4,2,figsize=(11,10)); freq=np.fft.rfftfreq(N,1/FS)
                for ax,col in zip(axes.flat,['abs_mean','rms','ac_rms','kurtosis_pearson','crest_factor_ac','dc_energy_ratio','spectral_centroid_hz','spectral_entropy_norm']):
                    vals=[g.loc[z,col].dropna().to_numpy() for z in masks.values()]; valid=[i for i,v in enumerate(vals) if len(v)]; ax.boxplot([vals[i] for i in valid],positions=[i+1 for i in valid]) if valid else None; ax.set_xticks(range(1,5),[f'{k}\nn={len(v)}' for k,v in zip(masks,vals)],fontsize=7); ax.set_title(col)
                fig.suptitle(f'L0 {c} {t}: original feature units'); fig.tight_layout(); fig.savefig(folder/f'{c}_{t}_boxplots.png',dpi=140); plt.close(fig)
                fig,axes=plt.subplots(4,3,figsize=(13,10));
                for j,(name,z) in enumerate(masks.items()):
                    h=g[z]; ax,sp,tf=axes[j]; ax.set_title(f'{name}: n={len(h)}'); sp.set_title('Median normalized AC spectrum'); tf.set_title('Example STFT (relative dB)')
                    if h.empty: continue
                    # Deterministic example: closest AC RMS to group median; tie lowest index.
                    row=h.assign(distance=(h.ac_rms-h.ac_rms.median()).abs()).sort_values(['distance','sample_index']).iloc[0]; i=int(row.sample_index); x=windows[0][i].astype(float); ac=x-x.mean(); ax.plot(np.arange(N)/FS*1000,x); ax.set_xlabel('ms'); ax.set_ylabel('raw units'); q=spectra[0][h.sample_index.to_numpy(int)]; med=np.nanmedian(q,axis=0); sp.plot(freq,med); sp.set_xlabel('Hz'); sp.set_ylabel('relative bin energy'); ff,tt,Z=stft(ac,fs=FS,nperseg=256,noverlap=192,boundary=None,padded=False); mag=np.abs(Z); db=20*np.log10(np.maximum(mag/max(mag.max(),1e-30),1e-6)); tf.pcolormesh(tt*1000,ff,db,vmin=-60,vmax=0,shading='auto'); tf.set_xlabel('ms'); tf.set_ylabel('Hz'); examples.append(dict(subset=t,true_class=c,group=name,sample_index=i,source_file=row.source_file,window_start=row.window_start,group_n=len(h)))
                fig.suptitle(f'L0 {c} {t} | individual waveform/STFT; group median spectrum'); fig.tight_layout(); fig.savefig(folder/f'{c}_{t}_signals.png',dpi=140); plt.close(fig)
                fig,axes=plt.subplots(4,1,figsize=(10,9),sharex=True); axes[0].plot(g.time_s,20*a,'.',label='FFT+DC'); axes[0].plot(g.time_s,20*b,'.',label='Raw+FFT+DC'); axes[0].legend(); axes[0].set_ylabel('Error %');
                for ax,col in zip(axes[1:],['abs_mean','ac_rms','spectral_entropy_norm']): ax.plot(g.time_s,g[col],'.-'); ax.set_ylabel(col)
                axes[-1].set_xlabel('Recording time (s)'); fig.suptitle(f'L0 {c} {t}'); fig.tight_layout(); fig.savefig(folder/f'{c}_{t}_time.png',dpi=140); plt.close(fig)
        save(pd.DataFrame(examples),out/'example_manifest.csv')

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path); ap.add_argument('--phase3-dir',type=Path); ap.add_argument('--preflight-only',action='store_true'); ap.add_argument('--no-plots',action='store_true'); args=ap.parse_args(); root=(args.root or Path(__file__).resolve().parent.parent).resolve(); base=root/'final_protocol'; out=base/'signal_analysis'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True)
    try:
        dirs=sorted(p for p in (base/'failure_analysis').glob('*') if (p/'summary.txt').is_file() and (p/'summary.txt').read_text().splitlines()[0]=='PHASE3_PASS'); require(args.phase3_dir or dirs,'No successful Phase 3'); phase=(args.phase3_dir or dirs[-1]).resolve(); print('Phase 3:',phase,flush=True)
        data,p,pair,x,sig,checks,manifest=validate(root,phase); save(checks,out/'recording_checks.csv'); save(manifest,out/'prediction_manifest.csv'); (out/'config.json').write_text(json.dumps(dict(phase3=str(phase),script_sha256=sha(Path(__file__)),profile_hashes={n:sha(phase/n) for n in ['sample_failure_profiles.csv','paired_sample_profiles.csv']},fs_documented_hz=FS,window=N,bands=BANDS,min_group_n=MIN_N,focus=FOCUS,subsets=SUBSETS),indent=2)); print('PREFLIGHT PASS: 100 predictions, 300 metrics, 40 MAT, 18400 windows, profiles verified',flush=True)
        if args.preflight_only: (out/'summary.txt').write_text('PREFLIGHT_PASS_ONLY\n'); return 0
        analyze(data,p,pair,x,out,not args.no_plots); text='PHASE4A_PASS\n18400 unique raw windows; all methods, loads, classes and subsets analyzed.\nAssociations only; no causal claims or significance tests. Correlated windows, nested subsets, repeated seeds, test reuse. Features computed on raw NPZ matched to MAT float32. Frequency axis uses documented 48 kHz. Low support (<5 finite windows per group) suppresses effect sizes; not an independence guarantee. Focus plots exploratory, example selected by median AC RMS. No training or inference.\n'; (out/'summary.txt').write_text(text); print(text,out); return 0
    except Exception:
        (out/'summary.txt').write_text('PHASE4A_FAILED\n'+traceback.format_exc()); traceback.print_exc(); return 2
if __name__=='__main__': sys.exit(main())
