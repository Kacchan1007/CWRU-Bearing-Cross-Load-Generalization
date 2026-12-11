"""Phase 3: descriptive cross-seed failure patterns. No training or inference."""
import argparse, itertools, json, sys, traceback
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from analyze_final_confusion_and_error_shifts import load_inputs
from inference_reproduction_and_sensitivity import METHODS, SEEDS, LOADS, CLASSES, RUNS, SUBSETS, PAIRS, KEY, require, sha, save

THRESHOLDS=(0.80,0.90,0.95,0.99)

def analyze(data,preds,probs,out,plots=True):
    samples=[]; hist=[]; directions=[]; confidence=[]; temporal=[]; pairrows=[]; pairsummary=[]; oracle=[]
    names=np.array(CLASSES); S=len(SEEDS)
    for l in LOADS:
        d=data[l]; y=d['y']; n=len(y); ix=np.arange(n)
        masks={t:np.isin(ix,idx) for t,idx in d['indices'].items()}
        E={}; P={}
        for m in METHODS:
            p=np.stack([preds[m,s,l] for s in SEEDS]); q=np.stack([probs[m,s,l] for s in SEEDS]); wrong=p!=y; e=wrong.sum(0); E[m]=e; P[m]=p
            conf=q.max(2); true=q[:,ix,y]; sortedq=np.sort(q,axis=2); margin=sortedq[:,:,-1]-sortedq[:,:,-2]
            votes=np.stack([((p==c)&wrong).sum(0) for c in range(10)],axis=1); maxvote=votes.max(1); ties=(votes==maxvote[:,None]).sum(1); dominant=np.where((e>0)&(ties==1),votes.argmax(1),-1)
            wc=np.divide((conf*wrong).sum(0),e,out=np.full(n,np.nan),where=e>0)
            f=pd.DataFrame(dict(method=m,test_load=l,sample_index=ix,source_file=d['sources'],window_start=d['starts'],true_class=names[y],error_count=e,error_frequency=e/S,mean_confidence=conf.mean(0),mean_true_probability=true.mean(0),mean_margin=margin.mean(0),mean_wrong_confidence=wc,dominant_wrong_class=[names[c] if c>=0 else '' for c in dominant],dominant_wrong_votes=maxvote,wrong_vote_tie=(e>0)&(ties>1),unanimous_same_wrong=(e==S)&(maxvote==S)))
            for j,s in enumerate(SEEDS):
                f[f'pred_seed_{s}']=names[p[j]]; f[f'confidence_seed_{s}']=conf[j]
            for t,mask in masks.items(): f['in_'+t]=mask
            for threshold in THRESHOLDS:
                f[f'high_conf_wrong_count_{threshold:.2f}']=((conf>=threshold)&wrong).sum(0)
            samples.append(f)
            # Fixed recording-relative time bins, based on full observed span, not predictions.
            bins=np.zeros(n,int)
            for source in np.unique(d['sources']):
                z=np.flatnonzero(d['sources']==source); start=d['starts'][z]; span=start.max()-start.min()+1024
                bins[z]=np.minimum(9,((start-start.min())*10//span).astype(int))
            for t,mask in masks.items():
                for c in [-1,*range(10)]:
                    z=mask if c==-1 else mask&(y==c); support=int(z.sum()); require(support>0,'Empty class')
                    ident=dict(method=m,test_load=l,subset=t,true_class='ALL' if c==-1 else CLASSES[c],support=support)
                    counts=np.bincount(e[z],minlength=S+1); require(counts.sum()==support,'Histogram conservation')
                    row=dict(**ident,mean_error_pct=100*e[z].mean()/S,stable_correct_pct=100*counts[0]/support,persistent_4plus_pct=100*counts[4:].sum()/support,always_wrong_pct=100*counts[5]/support,same_wrong_all5_pct=100*((e[z]==S)&(maxvote[z]==S)).mean())
                    for k in range(S+1): row[f'error_{k}_count']=int(counts[k]); row[f'error_{k}_pct']=100*counts[k]/support
                    hist.append(row)
                    for k in range(S+1):
                        zz=z&(e==k)
                        for threshold in THRESHOLDS:
                            hc=((conf>=threshold)&wrong).sum(0); nn=int(zz.sum()); confidence.append(dict(**ident,error_count=k,threshold=threshold,group_n=nn,any_high_conf_wrong_n=int((zz&(hc>0)).sum()),all_wrong_predictions_high_conf_n=int((zz&(e>0)&(hc==e)).sum()),mean_wrong_confidence=float(np.nanmean(wc[zz])) if k>0 and nn else np.nan))
                    if c>=0:
                        for target in range(10):
                            if target==c: continue
                            v=votes[:,target]; directions.append(dict(**ident,wrong_class=CLASSES[target],any_seed_n=int((z&(v>0)).sum()),at_least_4_seeds_n=int((z&(v>=4)).sum()),all_5_seeds_n=int((z&(v==5)).sum()),mean_vote_pct=100*v[z].mean()/S))
                for source in np.unique(d['sources']):
                    for b in range(10):
                        z=mask&(d['sources']==source)&(bins==b); nn=int(z.sum())
                        temporal.append(dict(method=m,test_load=l,subset=t,source_file=source,time_bin=b,support=nn,mean_error_pct=100*e[z].mean()/S if nn else np.nan,always_wrong_pct=100*(e[z]==S).mean() if nn else np.nan))
        for a,b in PAIRS:
            ea,eb=E[a],E[b]; pa,pb=P[a],P[b]; ca=pa==y; cb=pb==y; fixed=(~ca&cb).sum(0); new=(ca&~cb).sum(0)
            require(np.array_equal(ea-eb,fixed-new),'Paired conservation failed')
            f=pd.DataFrame(dict(before=a,after=b,test_load=l,sample_index=ix,source_file=d['sources'],window_start=d['starts'],true_class=names[y],before_error_count=ea,after_error_count=eb,fixed_seed_count=fixed,new_error_seed_count=new))
            for t,mask in masks.items(): f['in_'+t]=mask
            pairrows.append(f)
            for t,mask in masks.items():
                for c in [-1,*range(10)]:
                    z=mask if c==-1 else mask&(y==c); nn=int(z.sum()); ident=dict(before=a,after=b,test_load=l,subset=t,true_class='ALL' if c==-1 else CLASSES[c],support=nn)
                    for k,j in itertools.product(range(S+1),repeat=2):
                        count=int((z&(ea==k)&(eb==j)).sum()); pairsummary.append(dict(**ident,before_error_count=k,after_error_count=j,count=count,pct=100*count/nn))
                    oracle.append(dict(**ident,before_accuracy_pct=100*ca[:,z].mean(),after_accuracy_pct=100*cb[:,z].mean(),oracle_either_correct_pct=100*(ca[:,z]|cb[:,z]).mean(),both_wrong_pct=100*(~ca[:,z]&~cb[:,z]).mean(),always_wrong_both_n=int((z&(ea==S)&(eb==S)).sum()),always_fixed_n=int((z&(ea==S)&(eb==0)).sum()),always_new_error_n=int((z&(ea==0)&(eb==S)).sum()),improved_sample_n=int((z&(ea>eb)).sum()),worsened_sample_n=int((z&(ea<eb)).sum())))
    files={'sample_failure_profiles':samples,'failure_frequency':hist,'persistent_error_directions':directions,'confidence_by_error_count':confidence,'recording_time_bins':temporal,'paired_sample_profiles':pairrows,'paired_frequency_matrix':pairsummary,'complementarity_summary':oracle}
    frames={k:(pd.concat(v,ignore_index=True) if k in ('sample_failure_profiles','paired_sample_profiles') else pd.DataFrame(v)) for k,v in files.items()}
    h=frames['failure_frequency']; require(len(h)==660,'Expected 660 frequency rows'); require(len(frames['sample_failure_profiles'])==5*sum(len(data[l]['y']) for l in LOADS),'Sample profile count mismatch')
    for k,f in frames.items(): save(f,out/(k+'.csv'))
    # Equal-load mean, no pooling of correlated windows; no significance tests.
    metrics=['mean_error_pct','stable_correct_pct','persistent_4plus_pct','always_wrong_pct','same_wrong_all5_pct']+[f'error_{k}_pct' for k in range(6)]
    save(h.groupby(['method','subset','true_class'])[metrics].mean().reset_index(),out/'equal_load_failure_frequency.csv')
    if plots:
        import matplotlib.pyplot as plt
        pdir=out/'plots'; pdir.mkdir()
        for (m,l,t),g in h[h.true_class!='ALL'].groupby(['method','test_load','subset']):
            g=g.set_index('true_class').loc[CLASSES]; fig,ax=plt.subplots(figsize=(10,5)); bottom=np.zeros(10)
            for k in range(6):
                v=g[f'error_{k}_pct'].to_numpy(); ax.bar(CLASSES,v,bottom=bottom,label=f'{k}/5 wrong'); bottom+=v
            ax.set(ylim=(0,100),ylabel='Unique windows (%)',title=f'{m} | L{l} | {t}'); ax.tick_params(axis='x',rotation=45); ax.legend(ncol=3); fig.tight_layout(); fig.savefig(pdir/f'{m}_L{l}_{t}.png',dpi=140); plt.close(fig)
    return frames

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path); ap.add_argument('--phase2-dir',type=Path); ap.add_argument('--preflight-only',action='store_true'); ap.add_argument('--no-plots',action='store_true'); args=ap.parse_args()
    here=Path(__file__).resolve().parent; root=(args.root or here.parent).resolve(); protocol=root/'final_protocol'; out=protocol/'failure_analysis'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True)
    try:
        dirs=sorted(p for p in (protocol/'confusion_analysis').glob('*') if (p/'summary.txt').is_file() and (p/'summary.txt').read_text().splitlines()[0]=='PHASE2_PASS')
        require(args.phase2_dir is not None or bool(dirs),'No successful Phase 2'); phase2=(args.phase2_dir or dirs[-1]).resolve(); require((phase2/'summary.txt').read_text().splitlines()[0]=='PHASE2_PASS','Phase 2 not passed')
        src=Path(json.loads((phase2/'config.json').read_text())['source']); print('Phase 2:',phase2,'\nPhase 1C:',src,flush=True)
        data,preds,checks,manifest=load_inputs(root,src); old=pd.read_csv(phase2/'prediction_manifest.csv'); cols=KEY+['sha256']; pd.testing.assert_frame_equal(old[cols].sort_values(KEY).reset_index(drop=True),manifest[cols].sort_values(KEY).reset_index(drop=True)); save(checks,out/'preflight_checks.csv'); save(manifest,out/'prediction_manifest.csv')
        probs={}
        for m,s,l in RUNS:
            path=src/'predictions'/f'{m}_seed_{s}_load_{l}.csv'; f=pd.read_csv(path).sort_values('sample_index'); q=f[[f'p_{c}' for c in CLASSES]].to_numpy(float); require(sha(path)==manifest.set_index(KEY).loc[(m,s,l),'sha256'],'Prediction changed'); probs[m,s,l]=q
        (out/'config.json').write_text(json.dumps(dict(phase2=str(phase2),phase1c=str(src),script_sha256=sha(Path(__file__)),methods=METHODS,seeds=SEEDS,loads=LOADS,subsets=SUBSETS,pairs=PAIRS,confidence_thresholds=THRESHOLDS,time_bins=10,preflight_only=args.preflight_only),indent=2))
        print('PREFLIGHT PASS: 100 prediction hashes, 300 metric comparisons',flush=True)
        if args.preflight_only: (out/'summary.txt').write_text('PREFLIGHT_PASS_ONLY\n'); return 0
        frames=analyze(data,preds,probs,out,not args.no_plots)
        text='PHASE3_PASS\n'+ '\n'.join(f'{k}: {len(v)} rows' for k,v in frames.items())+'\nUnique windows within each model/load/subset; seeds not independent; subsets nested. Confidence is uncalibrated softmax. Thresholds descriptive. Time bins cover observed window span, not necessarily full recording. Oracle uses true labels and is not deployable. No causal or significance claims. No training or inference.\n'
        (out/'summary.txt').write_text(text); print(text, out,flush=True); return 0
    except Exception:
        (out/'summary.txt').write_text('PHASE3_FAILED\n'+traceback.format_exc()); traceback.print_exc(); return 2
if __name__=='__main__': sys.exit(main())
