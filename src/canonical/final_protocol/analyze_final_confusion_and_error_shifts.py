"""Phase 2: offline confusion and paired error analysis. No TensorFlow or training.
Place in final_protocol. Run with --preflight-only first; optional --sensitivity-dir PATH.
"""
import argparse, hashlib, itertools, json, traceback, sys
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from inference_reproduction_and_sensitivity import (METHODS, SEEDS, LOADS, CLASSES, KEY, RUNS, LABELS, TOL, METRICS, SUBSETS, PAIRS, INDEX_COLS, require, sha, save, exact_keys, scores, aggregate, validate_data)


def compare(a,b,cols,where):
    require(np.allclose(a[cols].to_numpy(float),b[cols].to_numpy(float),atol=TOL,rtol=0),f'Metric mismatch: {where}')


def load_inputs(root,src):
    require((src/'summary.txt').read_text().splitlines()[0]=='REPRODUCTION_AND_SENSITIVITY_PASS','Selected Phase 1C did not pass')
    cfg=json.loads((src/'config.json').read_text())
    require(cfg['methods']==METHODS and cfg['seeds']==SEEDS and cfg['loads']==LOADS and cfg['subsets']==SUBSETS,'Configuration mismatch')
    data,hashes,subsets=validate_data(root,Path(cfg['provenance']))
    for l in LOADS: require(hashes.loc[l,'sha256']==cfg['npz_hashes'][str(l)],f'NPZ hash mismatch L{l}')
    for t,df in subsets.items():
        saved=pd.read_csv(src/f'{t}_indices.csv')
        pd.testing.assert_frame_equal(saved[INDEX_COLS].sort_values(INDEX_COLS).reset_index(drop=True),df[INDEX_COLS].sort_values(INDEX_COLS).reset_index(drop=True),check_dtype=False)
    r=pd.read_csv(src/'reproduction_check.csv'); exact_keys(r,KEY,RUNS,'reproduction'); require(r['match'].eq(True).all(),'Reproduction not passed')
    ref=pd.read_csv(src/'sensitivity_all_runs.csv'); exact_keys(ref,KEY+['subset'],[(*k,t) for k in RUNS for t in SUBSETS],'metric'); ref=ref.set_index(KEY+['subset'])
    cw=pd.read_csv(src/'classwise_all_runs.csv'); exact_keys(cw,KEY+['subset','class_name'],[(*k,t,c) for k in RUNS for t in SUBSETS for c in CLASSES],'classwise'); cw=cw.set_index(KEY+['subset','class_name'])
    counts=pd.read_csv(src/'subset_counts.csv'); exact_keys(counts,['load','subset','class_name'],itertools.product(LOADS,SUBSETS,CLASSES),'subset counts'); counts=counts.set_index(['load','subset','class_name'])
    predictions={}; manifest=[]; checks=[]
    expected_files={f'{m}_seed_{s}_load_{l}.csv' for m,s,l in RUNS}
    require({p.name for p in (src/'predictions').glob('*.csv')}==expected_files,'Missing or extra prediction CSV')
    for k in RUNS:
        m,s,l=k; d=data[l]; y=d['y']; path=src/'predictions'/f'{m}_seed_{s}_load_{l}.csv'; h=sha(path)
        f=pd.read_csv(path).sort_values('sample_index').reset_index(drop=True)
        require(len(f)==len(y) and np.array_equal(f.sample_index,np.arange(len(y))),f'Index mismatch {k}')
        for col,val in zip(KEY,k): require(f[col].eq(val).all(),f'Run identity mismatch {k} {col}')
        for col,val in [('true_id',y),('true_class',np.array(CLASSES)[y]),('source_file',d['sources']),('window_start',d['starts'])]: require(np.array_equal(f[col],val),f'Metadata mismatch {k} {col}')
        probs=f[[f'p_{c}' for c in CLASSES]].to_numpy(float); p=probs.argmax(1)
        require(np.isfinite(probs).all() and (probs>=0).all() and (probs<=1).all() and np.allclose(probs.sum(1),1,atol=1e-5,rtol=0),f'Invalid probabilities {k}')
        require(np.array_equal(f.predicted_id,p) and np.array_equal(f.predicted_class,np.array(CLASSES)[p]),f'Prediction mismatch {k}')
        for t,idx in d['indices'].items():
            mask=np.zeros(len(y),bool); mask[idx]=True
            require(f[f'in_{t}'].isin([True,False]).all() and np.array_equal(f[f'in_{t}'],mask),f'Subset mismatch {k} {t}')
            yy=y[idx]; pp=p[idx]; key=(*k,t); sc=scores(yy,pp)
            require(ref.loc[key,'n_test']==len(idx),f'Size mismatch {key}')
            diff=max(abs(sc[v]-ref.loc[key,v]) for v in METRICS)
            pr,rc,f1,n=precision_recall_fscore_support(yy,pp,labels=LABELS,zero_division=0)
            old=cw.loc[key].loc[CLASSES,['precision','recall','f1_score','support']].to_numpy(float)
            cd=np.max(np.abs(np.column_stack([pr,rc,f1,n])-old))
            require(diff<=TOL and cd<=TOL,f'Classification metric mismatch {key}')
            require(np.array_equal(n,[counts.loc[l,t,c]['n'] for c in CLASSES]),f'Subset counts mismatch {key}')
            checks.append(dict(zip(KEY+['subset'],key),max_metric_diff=diff,max_classwise_diff=cd,status='PASS'))
        predictions[k]=p; manifest.append(dict(zip(KEY,k),file=str(path),sha256=h))
    return data,predictions,pd.DataFrame(checks),pd.DataFrame(manifest)


def analyze(data,predictions):
    cms=[]; shifts=[]; flows=[]; corrections=[]
    for m,s,l in RUNS:
        d=data[l]; p=predictions[m,s,l]
        for t,idx in d['indices'].items():
            y=d['y'][idx]; cm=confusion_matrix(y,p[idx],labels=LABELS); n=cm.sum(1)
            require(cm.sum()==len(idx) and (n>0).all(),'Invalid confusion matrix')
            for i,j in itertools.product(LABELS,repeat=2):
                cms.append(dict(method=m,seed=s,test_load=l,subset=t,true_class=CLASSES[i],predicted_class=CLASSES[j],count=int(cm[i,j]),support=int(n[i]),rate_pct=100*cm[i,j]/n[i]))
    for before,after in PAIRS:
        for s,l in itertools.product(SEEDS,LOADS):
            d=data[l]; a=predictions[before,s,l]; b=predictions[after,s,l]
            for t,idx in d['indices'].items():
                y=d['y'][idx]; pa=a[idx]; pb=b[idx]; ident=dict(before=before,after=after,seed=s,test_load=l,subset=t)
                for i in [-1,*LABELS]:
                    mask=np.ones(len(y),bool) if i==-1 else y==i
                    yy,aa,bb=y[mask],pa[mask],pb[mask]; n=len(yy); ca=aa==yy; cb=bb==yy
                    vals=dict(stay_correct=int((ca&cb).sum()),fixed=int((~ca&cb).sum()),new_error=int((ca&~cb).sum()),stay_wrong=int((~ca&~cb).sum()))
                    require(sum(vals.values())==n and vals['fixed']-vals['new_error']==int(cb.sum())-int(ca.sum()),'Transition conservation failed')
                    shifts.append(dict(**ident,true_class='ALL' if i==-1 else CLASSES[i],support=n,**vals,**{f'{k}_pct':100*v/n for k,v in vals.items()},wrong_same=int((~ca&~cb&(aa==bb)).sum()),wrong_changed=int((~ca&~cb&(aa!=bb)).sum()),net_accuracy_pp=100*(vals['fixed']-vals['new_error'])/n))
                    if i==-1: continue
                    mat=confusion_matrix(aa,bb,labels=LABELS)
                    for j,k in itertools.product(LABELS,repeat=2):
                        flows.append(dict(**ident,true_class=CLASSES[i],before_prediction=CLASSES[j],after_prediction=CLASSES[k],count=int(mat[j,k]),rate_pct=100*mat[j,k]/n))
                # Save paired events once, on original subset; subset flags permit reuse.
                if t=='original':
                    for ix in idx[a[idx]!=b[idx]]:
                        corrections.append(dict(before=before,after=after,seed=s,test_load=l,sample_index=int(ix),source_file=d['sources'][ix],window_start=int(d['starts'][ix]),true_class=CLASSES[d['y'][ix]],before_prediction=CLASSES[a[ix]],after_prediction=CLASSES[b[ix]]))
    return tuple(map(pd.DataFrame,(cms,shifts,flows,corrections)))


def plot_matrix(matrix,title,path,delta=False):
    fig,ax=plt.subplots(figsize=(9,8)); lim=max(1,np.abs(matrix).max()) if delta else 100
    im=ax.imshow(matrix,cmap='RdBu' if delta else 'Blues',vmin=-lim if delta else 0,vmax=lim)
    ax.set(xticks=LABELS,yticks=LABELS,xticklabels=CLASSES,yticklabels=CLASSES,xlabel='Predicted class',ylabel='True class',title=title)
    plt.setp(ax.get_xticklabels(),rotation=45,ha='right')
    for i,j in itertools.product(LABELS,repeat=2):
        v=matrix[i,j]; ax.text(j,i,f'{v:+.1f}' if delta else f'{v:.1f}',ha='center',va='center',fontsize=7,color='white' if abs(v)>lim*.65 else 'black')
    fig.colorbar(im,ax=ax,label='Percentage points (after - before)' if delta else 'Percent of true class'); fig.tight_layout(); fig.savefig(path,dpi=140); plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path); ap.add_argument('--sensitivity-dir',type=Path); ap.add_argument('--preflight-only',action='store_true'); ap.add_argument('--no-plots',action='store_true'); args=ap.parse_args()
    here=Path(__file__).resolve().parent; root=(args.root or (here if (here/'processed').is_dir() else here.parent)).resolve(); protocol=root/'final_protocol'
    out=protocol/'confusion_analysis'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True)
    try:
        dirs=sorted(p for p in (protocol/'sensitivity').glob('*') if (p/'summary.txt').is_file() and (p/'summary.txt').read_text().splitlines()[0]=='REPRODUCTION_AND_SENSITIVITY_PASS')
        require(args.sensitivity_dir is not None or bool(dirs),'No successful Phase 1C directory'); src=(args.sensitivity_dir or dirs[-1]).resolve(); print('Phase 1C:',src,flush=True)
        data,preds,checks,manifest=load_inputs(root,src); save(checks,out/'preflight_checks.csv'); save(manifest,out/'prediction_manifest.csv')
        (out/'config.json').write_text(json.dumps(dict(source=str(src),script_sha256=sha(Path(__file__)),phase1c_script_sha256=sha(Path(__file__).with_name('inference_reproduction_and_sensitivity.py')),methods=METHODS,seeds=SEEDS,loads=LOADS,subsets=SUBSETS,pairs=PAIRS,preflight_only=args.preflight_only),indent=2))
        print('PREFLIGHT PASS: 100 prediction files, 300 metric comparisons',flush=True)
        if args.preflight_only: (out/'summary.txt').write_text('PREFLIGHT_PASS_ONLY\n'); return 0
        cm,sh,flow,events=analyze(data,preds)
        require(len(cm)==30000 and len(sh)==3300 and len(flow)==300000,'Unexpected output row counts')
        save(cm,out/'confusion_per_seed.csv'); save(sh,out/'paired_error_shifts_per_seed.csv'); save(flow,out/'prediction_transitions_per_seed.csv'); save(events,out/'changed_predictions.csv')
        ckeys=['method','test_load','subset','true_class','predicted_class']; ag=aggregate(cm,ckeys,['count','support','rate_pct']); save(ag,out/'confusion_aggregate.csv')
        err=ag[ag.true_class!=ag.predicted_class].copy(); err['rank']=err.groupby(['method','test_load','subset']).rate_pct_mean.rank(method='min',ascending=False).astype(int); save(err.sort_values(['method','test_load','subset','rank','true_class','predicted_class']),out/'error_ranking.csv')
        skeys=['before','after','test_load','subset','true_class']; sm=['support','stay_correct','fixed','new_error','stay_wrong','stay_correct_pct','fixed_pct','new_error_pct','stay_wrong_pct','wrong_same','wrong_changed','net_accuracy_pp']; save(aggregate(sh,skeys,sm),out/'paired_error_shifts_aggregate.csv')
        # Equal-load averages computed within seed first, not pooled observations.
        equal=sh.groupby(['before','after','seed','subset','true_class'])[ ['stay_correct_pct','fixed_pct','new_error_pct','stay_wrong_pct','net_accuracy_pp'] ].mean().reset_index(); save(aggregate(equal,['before','after','subset','true_class'],['stay_correct_pct','fixed_pct','new_error_pct','stay_wrong_pct','net_accuracy_pp']),out/'paired_equal_load_aggregate.csv')
        save(aggregate(flow,['before','after','test_load','subset','true_class','before_prediction','after_prediction'],['count','rate_pct']),out/'prediction_transitions_aggregate.csv')
        deltas=[]
        for before,after in PAIRS:
            keys=['seed','test_load','subset','true_class','predicted_class']; a=cm[cm.method==before].set_index(keys).sort_index(); b=cm[cm.method==after].set_index(keys).sort_index(); require(a.index.equals(b.index),'Unpaired confusion cells'); d=(b.rate_pct-a.rate_pct).rename('delta_pp').reset_index(); d['before']=before; d['after']=after; deltas.append(d)
        delta=pd.concat(deltas,ignore_index=True); save(delta,out/'confusion_deltas_per_seed.csv'); da=aggregate(delta,['before','after','test_load','subset','true_class','predicted_class'],['delta_pp']); save(da,out/'confusion_deltas_aggregate.csv')
        # Class rankings based on mean recall, not cherry-picked classes.
        diag=ag[ag.true_class==ag.predicted_class].copy(); diag['error_pct_mean']=100-diag.rate_pct_mean; save(diag.sort_values(['method','test_load','subset','rate_pct_mean']),out/'class_difficulty.csv')
        if not args.no_plots:
            plots=out/'plots'; plots.mkdir()
            for (m,l,t),g in ag.groupby(['method','test_load','subset']):
                mat=g.pivot(index='true_class',columns='predicted_class',values='rate_pct_mean').loc[CLASSES,CLASSES].to_numpy(); plot_matrix(mat,f'{m} | L{l} | {t} | 5-seed mean',plots/f'{m}_L{l}_{t}.png')
            for (a,b,l,t),g in da.groupby(['before','after','test_load','subset']):
                mat=g.pivot(index='true_class',columns='predicted_class',values='delta_pp_mean').loc[CLASSES,CLASSES].to_numpy(); plot_matrix(mat,f'{b} minus {a} | L{l} | {t}',plots/f'{b}_minus_{a}_L{l}_{t}.png',True)
        (out/'summary.txt').write_text('PHASE2_PASS\n100 prediction files verified against current NPZ and Phase 1C metrics.\n300 confusion matrices; 300 paired run/subset comparisons; 3300 overall/class transition rows.\nRates use true-class support. Mean/std across five seeds (ddof=1).\nSubsets nested; seeds and windows not independent. Pairwise differences descriptive, not causal effects or significance tests.\nNo training or inference. Historical sample prediction identity not established.\n',encoding='utf-8'); print('PHASE2_PASS:',out,flush=True); return 0
    except Exception:
        (out/'summary.txt').write_text('PHASE2_FAILED\n'+traceback.format_exc()); traceback.print_exc(); print('Inspect:',out); return 2

if __name__=='__main__': sys.exit(main())
