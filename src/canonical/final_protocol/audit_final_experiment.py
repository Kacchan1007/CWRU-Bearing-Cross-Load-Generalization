#!/usr/bin/env python3
"""Read-only CWRU audit. Writes only a new timestamped audit directory.
Run from the project root: python final_protocol/audit_final_experiment.py
No training or prediction. Requires numpy, pandas, scipy, tensorflow (model checks).
"""
import argparse, hashlib, json, os, sys, zipfile
from datetime import datetime
from pathlib import Path
from collections import defaultdict
from itertools import product
import numpy as np
import pandas as pd
from scipy.io import loadmat

CLASSES = ['Ball_007','Ball_014','Ball_021','IR_007','IR_014','IR_021','Normal','OR_007','OR_014','OR_021']
METHODS = ['raw_only','fft_only','raw_fft','fft_only_dc','raw_fft_dc']
SEEDS = [1,7,21,42,123]
LOADS = list(range(4))
KEY = ['method','seed','test_load']
W = 1024
PARAMS = {m:219786 if m.startswith('raw_fft') else 102346 for m in METHODS}
EXPECTED = set(product(METHODS,SEEDS,LOADS))
PREFIX = dict(zip(CLASSES,['B007','B014','B021','IR007','IR014','IR021','Normal','OR007@6','OR014@6','OR021@6']))
CHECKS, SOURCES, SPLITS, RUNS, DUPLICATES = [], [], [], [], []

def note(status, check, detail):
    CHECKS.append(dict(status=status,check=check,detail=str(detail)))
    if status != 'PASS': print(f'{status}: {check}: {detail}',flush=True)

def require(ok, check, detail=''):
    note('PASS' if ok else 'FAIL',check,detail)
    return bool(ok)

def digest(a):
    a=np.ascontiguousarray(a,dtype='<f4').copy(); a[a==0]=0
    return hashlib.sha256(a.tobytes()).hexdigest()

def file_sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""): h.update(b)
    return h.hexdigest()

def close(a,b):
    return np.allclose(a,b,rtol=1e-8,atol=1e-10,equal_nan=False)

def readcsv(p):
    try: return pd.read_csv(p)
    except Exception as e: note('FAIL',str(p.name),e); return None

def readjson(p):
    try: return json.loads(p.read_text(encoding='utf-8-sig'))
    except Exception as e: note('FAIL',str(p),e); return None

def keys(df, cols, expected, name):
    if df is None: return False
    try:
        actual=set(df[cols].itertuples(index=False,name=None))
        return require(not df.duplicated(cols).any() and actual==expected,name,f'rows={len(df)}, missing={len(expected-actual)}, extra={len(actual-expected)}, duplicates={df.duplicated(cols).sum()}')
    except Exception as e: note('FAIL',name,e); return False

def audit_data(root):
    windows=defaultdict(list); recordings=defaultdict(list); assignments=[]; counts={}
    # Index by filename; do not silently choose among multiple copies.
    raw_index=defaultdict(list)
    for p in root.rglob('*.mat'): raw_index[p.name.lower()].append(p)
    for l in LOADS:
        p=root/'processed'/f'CWRU_48k_load_{l}_CNN_data.npz'
        try:
            with np.load(p,allow_pickle=False) as z:
                X=z['data']; y=z['label_ids']; names=z['labels'].astype(str); src=z['source_file'].astype(str); st=z['window_start']; loads=z['load_hp']; cls=z['class_names'].astype(str)
                assert X.shape==(4600,32,32) and X.dtype==np.float32 and np.isfinite(X).all(), 'unexpected shape/dtype/nonfinite data'
                assert all(a.shape==(4600,) for a in [y,names,src,st,loads]), 'metadata shape'
                assert y.dtype.kind in 'iu' and st.dtype.kind in 'iu' and np.all((y>=0)&(y<10)) and np.all(st>=0), 'invalid label/start'
                assert list(cls)==CLASSES and np.array_equal(names,np.array(CLASSES)[y]), 'class mapping'
                assert np.all(loads==l) and np.all(np.bincount(y,minlength=10)==460), 'load/class count'
                assert all(int(z[k])==v for k,v in [('window_size',1024),('step_size',128),('samples_per_class',460),('sampling_rate_hz',48000)]), 'metadata mismatch'
                require(True,f'NPZ load {l}',f'{X.shape}; 10 classes x 460; class mapping verified; sha256={file_sha(p)}')
            X=X.reshape(-1,W); count=dict(train=0,val=0,gap=0,test=len(y))
            for c,cn in enumerate(CLASSES):
                ix=np.where(y==c)[0]; ix=ix[np.argsort(st[ix])]; s=st[ix]; expected=f'{PREFIX[cn]}_{l}.mat'; source=str(src[ix[0]])
                require(np.all(src[ix]==expected),f'source mapping L{l} {cn}',expected)
                require(len(np.unique(s))==460 and np.all(s%128==0),f'window indices L{l} {cn}')
                span=int(s[-1]-s[0]); a=np.full(len(s),'gap',dtype='<U5'); a[s<=s[0]+.70*span]='train'; a[s>=s[0]+.80*span]='val'
                tr=s[a=='train']; va=s[a=='val']; gap=int(va.min()-tr.max()-W) if len(tr) and len(va) else -1
                require(gap>=0,f'blocked separation L{l} {cn}',f'gap={gap} raw points')
                overlap=np.maximum(0,W-np.diff(s))/W
                union=W+np.minimum(W,np.diff(s)).sum()
                row=dict(load=l,class_name=cn,source_file=source,n_windows=len(s),mean_adjacent_overlap=float(overlap.mean()),max_adjacent_overlap=float(overlap.max()),fraction_adjacent_overlapping=float((overlap>0).mean()),unique_raw_points_covered=int(union),n_train=len(tr),n_val=len(va),n_gap=int((a=='gap').sum()),raw_gap=gap)
                SPLITS.append(row)
                for j,part in zip(ix,a):
                    assignments.append((l,str(src[j]),int(st[j]),int(y[j]),CLASSES[y[j]],str(part)))
                    count[str(part)]+=1
                    windows[digest(X[j])].append((l,int(j),cn,str(src[j]),int(st[j]),str(part)))
                matches=raw_index[expected.lower()]
                rawrow=dict(load=l,class_name=cn,source_file=expected,mat_matches=len(matches),sampling_rate_verified=False)
                if len(matches)!=1:
                    note('WARNING' if not matches else 'FAIL',f'raw provenance L{l} {cn}',f'{len(matches)} MAT files; cannot uniquely verify')
                else:
                    try:
                        mat=loadmat(matches[0]); candidates=sorted(k for k in mat if k.endswith('_DE_time'))
                        override={'IR014_1.mat':'X175_DE_time','IR021_3.mat':'X217_DE_time'}.get(expected)
                        if cn=='Normal': override=f'X{97+l:03d}_DE_time'
                        k=override or (candidates[0] if len(candidates)==1 else None)
                        assert k in mat, f'ambiguous/missing DE channel: {candidates}'
                        sig=np.asarray(mat[k],dtype=np.float32).reshape(-1)
                        assert np.isfinite(sig).all() and s[-1]+W<=len(sig), 'invalid raw signal or window bounds'
                        starts=np.arange(0,len(sig)-W+1,128); expected_starts=starts[np.rint(np.linspace(0,len(starts)-1,460)).astype(int)]
                        require(np.array_equal(s,expected_starts),f'window selection L{l} {cn}')
                        equal=all(np.array_equal(X[j],sig[t:t+W]) for j,t in zip(ix,s))
                        require(equal,f'raw window contents L{l} {cn}',f'{k}: all {len(ix)} windows checked')
                        rawrow.update(path=str(matches[0]),de_key=k,signal_length=len(sig),exact_window_match=equal,signal_sha256=digest(sig),file_sha256=file_sha(matches[0]),mat_keys=';'.join(sorted(k for k in mat if not k.startswith('__'))))
                        recordings[digest(sig)].append((l,cn,expected))
                    except Exception as e: note('FAIL',f'raw provenance L{l} {cn}',e)
                SOURCES.append(rawrow)
            counts[l]=count
        except Exception as e: note('FAIL',f'NPZ load {l}',e)
    for h,items in windows.items():
        if len(items)>1:
            cross=len({i[0] for i in items})>1; conflict=len({i[2] for i in items})>1; tv=any(len({i[5] for i in items if i[0]==l}&{'train','val'})==2 for l in LOADS)
            DUPLICATES.append(dict(kind='window',sha256=h,cross_load=cross,label_conflict=conflict,train_val_duplicate=tv,members=json.dumps(items)))
    for h,items in recordings.items():
        if len(items)>1: DUPLICATES.append(dict(kind='recording',sha256=h,cross_load=len({i[0] for i in items})>1,label_conflict=len({i[1] for i in items})>1,members=json.dumps(items)))
    serious=[d for d in DUPLICATES if d['cross_load'] or d['label_conflict'] or d.get('train_val_duplicate')]
    if DUPLICATES and not serious: note('WARNING','within-split duplicates',f'{len(DUPLICATES)} exact duplicate groups; no cross-load/label/train-val conflict detected. Review exact_duplicates.csv.')
    if len(counts)==4: require(not serious,'exact duplicate leakage/conflicts',f'{len(serious)} problematic hash groups; {len(DUPLICATES)} duplicate groups overall; exact equality only')
    note('WARNING','physical sampling rate','NPZ builder hardcodes 48000 Hz; MAT sample count and channel name alone do not prove sample rate. Verify official recording metadata, especially Normal, before physical Hz interpretation.')
    note('WARNING','independence','Same recording/bearing windows are correlated; blocked validation does not guarantee independent recordings or unseen bearings.')
    return pd.DataFrame(assignments,columns=['load','source_file','window_start','label_id','class_name','assignment']),counts

def audit_split(out, expected):
    cols=list(expected.columns); actual=readcsv(out/'split_audit'/'split_assignment.csv')
    if actual is not None:
        try: require(not actual.duplicated(cols[:-1]).any() and set(actual[cols].itertuples(index=False,name=None))==set(expected.itertuples(index=False,name=None)),'saved split assignment','matches independent reconstruction for all loads')
        except Exception as e: note('FAIL','saved split assignment',e)
    a=readcsv(out/'split_audit'/'split_audit_summary.csv')
    if a is not None:
        try:
            s=pd.DataFrame(SPLITS); m=s.merge(a,on=['load','source_file'],validate='one_to_one')
            ok=len(m)==len(s)==len(a)==40
            for x,y in [('n_windows','n_total_windows'),('n_train','n_train_windows'),('n_val','n_val_windows'),('n_gap','n_gap_windows'),('raw_gap','min_raw_gap_samples')]: ok &= np.array_equal(m[x],m[y])
            ok &= (m.train_val_raw_overlap.astype(str).str.lower()=='false').all()
            require(ok,'saved split summary','40 recording groups; counts and gap checked')
        except Exception as e: note('FAIL','saved split summary',e)

def audit_aggregate(df, agg, groups, mapping, name):
    if df is None or agg is None: return
    try:
        expected=df.groupby(groups).agg(**mapping).reset_index(); m=expected.merge(agg,on=groups,suffixes=('_calc','_saved'),validate='one_to_one')
        ok=len(m)==len(expected)==len(agg)
        for col in mapping: ok &= close(m[col+'_calc'],m[col+'_saved'])
        require(ok,name,f'{len(m)} groups; sample std ddof=1')
    except Exception as e: note('FAIL',name,e)

def audit_results(out, counts, skip_models):
    config=readjson(out/'final_protocol_config.json') or {}
    cfg={'seeds':SEEDS,'all_loads':LOADS,'methods_to_run':METHODS,'class_names':CLASSES,'smoke_test':False,'train_region_end':.70,'val_region_start':.80,'window_size':1024,'epochs':50,'batch_size':64,'learning_rate':.001,'early_stopping_patience':8,'lr_patience':3,'enable_determinism':True}
    for k,v in cfg.items(): require(config.get(k)==v,'config '+k,f'actual={config.get(k)!r}, expected={v!r}')
    df=readcsv(out/'final_ablation_all_runs.csv'); cf=readcsv(out/'final_ablation_classwise_all_runs.csv')
    valid=keys(df,KEY,EXPECTED,'100 run keys'); cvalid=keys(cf,KEY+['class_name'],{(*k,c) for k in EXPECTED for c in CLASSES},'1000 classwise keys')
    mapping={f'{k}_{s}':(k,s) for k in ['accuracy','macro_f1','macro_precision','macro_recall'] for s in ['mean','std']}; mapping.update(parameter_count=('parameter_count','first'),training_seconds_mean=('training_seconds','mean'))
    audit_aggregate(df,readcsv(out/'final_ablation_aggregate.csv'),['method','test_load'],mapping,'overall aggregate')
    mapping={f'{k}_{s}':(src,s) for k,src in [('precision','precision'),('recall','recall'),('f1','f1_score')] for s in ['mean','std']}; mapping['support_mean']=('support','mean')
    audit_aggregate(cf,readcsv(out/'final_ablation_classwise_aggregate.csv'),['method','test_load','class_name'],mapping,'classwise aggregate')
    pc=readcsv(out/'final_ablation_parameter_counts.csv')
    if pc is not None:
        try: require(len(pc)==5 and dict(zip(pc.method,pc.parameter_count))==PARAMS,'parameter summary')
        except Exception as e: note('FAIL','parameter summary',e)
    tf=None
    if not skip_models:
        try:
            os.environ['CUDA_VISIBLE_DEVICES']='-1'; import tensorflow as tf
            tf.config.set_visible_devices([], 'GPU')
        except Exception as e: tf=None; note('WARNING','model deserialization unavailable',e)
    if tf is None: note('WARNING','model verification','Only archive presence/CRC checks; shapes/parameter counts not verified by loading.')
    for i,(method,seed,l) in enumerate(sorted(EXPECTED),1):
        tag=f'{method}/seed_{seed}/test_load_{l}'; p=out/tag; row=dict(method=method,seed=seed,test_load=l); before=len(CHECKS)
        try:
            for name in ['best_model.keras','metrics.json','classification_report.csv','training_history.csv','confusion_matrix.png']:
                require((p/name).is_file() and (p/name).stat().st_size>0,tag+'/'+name)
            row['model_sha256']=file_sha(p/'best_model.keras')
            with zipfile.ZipFile(p/'best_model.keras') as z: require(z.testzip() is None and {'config.json','model.weights.h5'}<=set(z.namelist()),tag+' archive')
            if tf is not None:
                model=tf.keras.models.load_model(p/'best_model.keras',compile=False)
                shapes=sorted(tuple(t.shape[1:]) for t in model.inputs); expected=([(1024,1)] if method=='raw_only' else [(513,1),(1024,1)] if method.startswith('raw_fft') else [(513,1)])
                require(shapes==expected and len(model.outputs)==1 and tuple(model.outputs[0].shape[1:])==(10,) and model.count_params()==PARAMS[method],tag+' actual model',f'inputs={shapes}, params={model.count_params()}')
                del model; tf.keras.backend.clear_session()
            j=readjson(p/'metrics.json'); h=readcsv(p/'training_history.csv'); r=pd.read_csv(p/'classification_report.csv',index_col=0)
            assert j is not None and h is not None
            assert (j['method'],j['seed'],j['test_load'])==(method,seed,l) and j['parameter_count']==PARAMS[method], 'run identity/params'
            train=[x for x in LOADS if x!=l]; assert j['train_loads']=='+'.join(map(str,train))
            if len(counts)==4: assert j['n_train']==sum(counts[x]['train'] for x in train) and j['n_val']==sum(counts[x]['val'] for x in train) and j['n_test']==counts[l]['test'], 'split counts'
            assert 1<=len(h)==j['epochs_ran']<=50 and np.isfinite(h[['loss','val_loss']]).all().all() and close(h.val_loss.min(),j['best_val_loss']), 'history mismatch'
            for k,rk,col in [('accuracy','accuracy','precision'),('macro_f1','macro avg','f1-score'),('macro_precision','macro avg','precision'),('macro_recall','macro avg','recall'),('weighted_f1','weighted avg','f1-score')]: assert 0<=j[k]<=1 and close(j[k],r.loc[rk,col]), f'metric mismatch {k}'
            assert np.all(r.loc[CLASSES,'support']==460), 'class support'
            if valid:
                rr=df[(df.method==method)&(df.seed==seed)&(df.test_load==l)].iloc[0]
                for k,v in j.items():
                    if k in rr.index: assert (close(rr[k],v) if isinstance(v,(int,float)) else str(rr[k])==str(v)), f'run CSV mismatch {k}'
            if cvalid:
                cc=cf[(cf.method==method)&(cf.seed==seed)&(cf.test_load==l)].set_index('class_name').loc[CLASSES]
                assert close(cc[['precision','recall','f1_score','support']],r.loc[CLASSES,['precision','recall','f1-score','support']]), 'classwise CSV mismatch'
            require(True,tag+' metrics/history reconciliation')
        except Exception as e: note('FAIL',tag,str(e))
        row['status']='FAIL' if any(x['status']=='FAIL' for x in CHECKS[before:]) else 'PASS' if tf is not None else 'WARNING'; RUNS.append(row)
        if i%10==0: print(f'Checked {i}/100 runs',flush=True)
    note('WARNING','inference reproduction','Not performed in Phase 1. Saved metrics agreement does not establish prediction reproducibility; next phase must re-infer all 100 models.')
    note('WARNING','historical provenance','Current files/config cannot establish immutable training-time hashes or prove every run used the exact same code/environment.')
    note('WARNING','test reuse and capacity','All four loads previously inspected. Further tuning needs independent validation. Raw+FFT has different capacity and branch architecture; equal parameter counts alone do not establish causal fusion benefit.')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--project-root',type=Path); ap.add_argument('--skip-model-load',action='store_true'); args=ap.parse_args()
    here=Path(__file__).resolve().parent; root=args.project_root or (here.parent if (here.parent/'processed').is_dir() else here)
    if not (root/'processed').is_dir(): ap.error('Cannot find processed/. Use --project-root PATH')
    out=root/'final_protocol'/'outputs'; dest=root/'final_protocol'/'audit'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); dest.mkdir(parents=True)
    print('Project:',root,'\nAudit:',dest,flush=True)
    try:
        expected,counts=audit_data(root); audit_split(out,expected); audit_results(out,counts,args.skip_model_load)
    except Exception as e: note('FAIL','unexpected audit exception',repr(e))
    finally:
        for name,rows in [('audit_checks',CHECKS),('source_inventory',SOURCES),('window_overlap_and_split',SPLITS),('run_inventory',RUNS),('exact_duplicates',DUPLICATES)]:
            pd.DataFrame(rows or ([dict(kind='none')] if name=='exact_duplicates' else [dict(status='not_available')])).to_csv(dest/(name+'.csv'),index=False,encoding='utf-8-sig')
        totals={s:sum(x['status']==s for x in CHECKS) for s in ['PASS','WARNING','FAIL']}
        verdict='FAIL' if totals['FAIL'] else 'REVIEW_REQUIRED' if totals['WARNING'] else 'PASS'
        report=f'VERDICT: {verdict}\n{totals}\nChecks are not independent experiments.\n'+'\n'.join(f"{x['status']} | {x['check']} | {x['detail']}" for x in CHECKS if x['status']!='PASS')
        (dest/'audit_summary.txt').write_text(report,encoding='utf-8'); print(report,flush=True); print('Saved:',dest,flush=True)
    return 2 if totals['FAIL'] else 0

if __name__=='__main__': sys.exit(main())
