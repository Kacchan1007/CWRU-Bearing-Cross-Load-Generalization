"""Phase 1C: read-only inference reproduction and test-window sensitivity.
Place beside run_final_ablation.py. No training. New timestamped output each run.
Run: python -u final_protocol/inference_reproduction_and_sensitivity.py
Optional: --provenance-dir PATH --audit-dir PATH --cpu --preflight-only
"""
import argparse
import gc
import hashlib
import itertools
import json
import os
import platform
import sys
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, balanced_accuracy_score,
                             precision_recall_fscore_support)

METHODS = ['raw_only', 'fft_only', 'raw_fft', 'fft_only_dc', 'raw_fft_dc']
SEEDS = [1, 7, 21, 42, 123]
LOADS = [0, 1, 2, 3]
CLASSES = ['Ball_007','Ball_014','Ball_021','IR_007','IR_014','IR_021',
           'Normal','OR_007','OR_014','OR_021']
KEY = ['method','seed','test_load']
RUNS = list(itertools.product(METHODS, SEEDS, LOADS))
LABELS = np.arange(10)
N = 1024
TOL = 1e-6  # absolute metric tolerance; less than one test-window accuracy step
METRICS = ['accuracy','macro_f1','macro_precision','macro_recall','weighted_f1','balanced_accuracy']
SUBSETS = ['original','nonoverlap','balanced_nonoverlap']
PAIRS = [('raw_only','fft_only'),('fft_only','raw_fft'),
         ('fft_only','fft_only_dc'),('raw_fft','raw_fft_dc'),
         ('fft_only_dc','raw_fft_dc')]
INDEX_COLS = ['load','class_name','source_file','sample_index','window_start']


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def save(df, path):
    tmp = path.with_suffix(path.suffix + '.tmp')
    df.to_csv(tmp, index=False, encoding='utf-8-sig')
    tmp.replace(path)


def latest(parent, filename, explicit):
    if explicit is not None:
        return explicit.resolve()
    dirs = sorted(p for p in parent.glob('*') if p.is_dir() and (p/filename).is_file())
    require(bool(dirs), f'No {filename} found under {parent}')
    return dirs[-1]  # deliberately do not silently skip a newer failed audit


def exact_keys(df, cols, expected, label):
    require(not df.duplicated(cols).any(), f'Duplicate {label} keys')
    require(set(df[cols].itertuples(index=False,name=None)) == set(expected), f'Unexpected/missing {label} keys')


def greedy(starts):
    chosen=[]; end=-1
    for i in np.argsort(starts,kind='stable'):
        if starts[i]>=end:
            chosen.append(int(i)); end=int(starts[i])+N
    return np.asarray(chosen,dtype=int)


def validate_data(root, prov):
    require((prov/'provenance_summary.txt').read_text(encoding='utf-8').splitlines()[0].strip() == 'VERDICT: DOCUMENTED_PROVENANCE_PASS', 'Selected Phase 1B report is not PASS')
    rec=pd.read_csv(prov/'recording_provenance.csv')
    exact_keys(rec,['load','class_name'],itertools.product(LOADS,CLASSES),'recording')
    for col,val in [('local_status','PASS'),('reference_status','MATCH_OFFICIAL_DE'),('sampling_status','DOCUMENTED_48K_MATCHED_RECORDING')]:
        require(rec[col].eq(val).all(),f'Invalid provenance status: {col}')
    hashes=pd.read_csv(prov/'npz_hashes.csv').set_index('load',verify_integrity=True)
    require(set(hashes.index)==set(LOADS),'Missing NPZ hash')
    data={}; rows=[]
    for l in LOADS:
        path=root/'processed'/f'CWRU_48k_load_{l}_CNN_data.npz'
        require(sha(path)==hashes.loc[l,'sha256'],f'NPZ SHA256 mismatch: {path}')
        with np.load(path,allow_pickle=False) as z:
            x=z['data']; y=z['label_ids']; starts=z['window_start']; sources=z['source_file'].astype(str)
            require(x.shape[0]==4600 and x.reshape(4600,-1).shape[1]==N and np.isfinite(x).all(),f'Invalid input L{l}')
            require(y.shape==(4600,) and np.issubdtype(y.dtype,np.integer) and np.array_equal(np.unique(y),LABELS),f'Invalid labels L{l}')
            require(list(z['class_names'].astype(str))==CLASSES and np.array_equal(z['labels'].astype(str),np.array(CLASSES)[y]),f'Label map mismatch L{l}')
            require(starts.shape==(4600,) and np.issubdtype(starts.dtype,np.integer) and (starts>=0).all() and sources.shape==(4600,),f'Invalid metadata L{l}')
            require(int(z['sampling_rate_hz'])==48000 and np.all(z['load_hp']==l),f'Invalid fs/load L{l}')
        data[l]={'path':path,'y':y,'starts':starts,'sources':sources}
        for c,cn in enumerate(CLASSES):
            idx=np.flatnonzero(y==c); r=rec[(rec.load==l)&(rec.class_name==cn)].iloc[0]
            require(len(idx)==460 and len(np.unique(starts[idx]))==460 and np.all(sources[idx]==r.source_file) and starts[idx].max()+N<=r.signal_length,f'Invalid source/count L{l} {cn}')
            keep=idx[greedy(starts[idx])]
            require(len(keep)==r.existing_nonoverlap_capacity,f'Capacity mismatch L{l} {cn}')
            rows.extend((l,cn,sources[i],int(i),int(starts[i])) for i in keep)
    non=pd.DataFrame(rows,columns=INDEX_COLS)
    cap=int(non.groupby(['load','class_name']).size().min())
    bal=pd.concat([g.sort_values('window_start').iloc[np.linspace(0,len(g)-1,cap,dtype=int)] for _,g in non.groupby(['load','class_name'],sort=True)],ignore_index=True)
    require(cap==62 and len(non)==15702 and len(bal)==2480,'Unexpected Phase 1B subset counts; review before proceeding')
    subsets={}
    for name,calc in [('nonoverlap',non),('balanced_nonoverlap',bal)]:
        saved=pd.read_csv(prov/f'{name}_indices.csv')
        require(not saved.duplicated(['load','sample_index']).any(),f'Duplicate indices {name}')
        pd.testing.assert_frame_equal(saved[INDEX_COLS].sort_values(INDEX_COLS).reset_index(drop=True),calc.sort_values(INDEX_COLS).reset_index(drop=True),check_dtype=False)
        for _,g in saved.groupby(['load','source_file']):
            require(np.all(np.diff(np.sort(g.window_start))>=N),f'Overlap in {name}')
        subsets[name]=saved
    for l,d in data.items():
        d['indices']={'original':np.arange(len(d['y']))}
        for name,df in subsets.items():
            d['indices'][name]=np.sort(df.loc[df.load==l,'sample_index'].to_numpy(dtype=int))
    return data,hashes,subsets


def scores(y,p):
    return dict(accuracy=accuracy_score(y,p),macro_f1=f1_score(y,p,labels=LABELS,average='macro',zero_division=0),macro_precision=precision_score(y,p,labels=LABELS,average='macro',zero_division=0),macro_recall=recall_score(y,p,labels=LABELS,average='macro',zero_division=0),weighted_f1=f1_score(y,p,labels=LABELS,average='weighted',zero_division=0),balanced_accuracy=balanced_accuracy_score(y,p))


def preflight(root, audit):
    base=root/'final_protocol'/'outputs'
    require((audit/'audit_summary.txt').is_file(),'Audit summary missing')
    checks=pd.read_csv(audit/'audit_checks.csv')
    require(not checks.status.eq('FAIL').any(),'Phase 1A contains FAIL')
    inv=pd.read_csv(audit/'run_inventory.csv')
    exact_keys(inv,KEY,RUNS,'audit inventory'); require(inv.status.eq('PASS').all(),'Audit model checks not all PASS')
    expected=pd.read_csv(base/'final_ablation_all_runs.csv')
    exact_keys(expected,KEY,RUNS,'run metrics')
    cw=pd.read_csv(base/'final_ablation_classwise_all_runs.csv')
    exact_keys(cw,KEY+['class_name'],[(*k,c) for k in RUNS for c in CLASSES],'classwise metrics')
    require(np.isfinite(expected[METRICS[:-1]].to_numpy()).all(),'Nonfinite reference metrics')
    require(np.isfinite(cw[['precision','recall','f1_score','support']].to_numpy()).all() and cw.support.eq(460).all(),'Invalid classwise reference')
    paths={}; model_hashes={}
    inv=inv.set_index(KEY); expected=expected.set_index(KEY); cw=cw.set_index(KEY+['class_name'])
    for k in RUNS:
        m,s,l=k; p=base/m/f'seed_{s}'/f'test_load_{l}'/'best_model.keras'
        h=sha(p); require(h==inv.loc[k,'model_sha256'],f'Model changed since audit: {k}')
        paths[k]=p; model_hashes[k]=h
    return expected,cw,paths,model_hashes


def aggregate(df,keys,metrics):
    ag=df.groupby(keys,sort=True)[metrics].agg(['mean','std']).reset_index()
    ag.columns=['_'.join(x).rstrip('_') for x in ag.columns]
    return ag


def summarize(rows,classrows,out):
    df=pd.DataFrame(rows); cf=pd.DataFrame(classrows)
    exact_keys(df,KEY+['subset'],[(*k,t) for k in RUNS for t in SUBSETS],'sensitivity rows')
    save(df,out/'sensitivity_all_runs.csv'); save(cf,out/'classwise_all_runs.csv')
    save(aggregate(df,['method','test_load','subset'],METRICS),out/'sensitivity_aggregate.csv')
    save(aggregate(cf,['method','test_load','subset','class_name'],['precision','recall','f1_score','support']),out/'classwise_aggregate.csv')
    # Average four loads equally for each seed, then mean/std over seeds, not 20 independent runs.
    overall=df.groupby(['method','seed','subset'])[METRICS].mean().reset_index()
    save(aggregate(overall,['method','subset'],METRICS),out/'overall_equal_load_aggregate.csv')
    deltas=[]
    for before,after in PAIRS:
        a=df[df.method==before].set_index(['seed','test_load','subset']); b=df[df.method==after].set_index(['seed','test_load','subset'])
        for key in a.index:
            deltas.append(dict(before=before,after=after,seed=key[0],test_load=key[1],subset=key[2],**{f'{m}_delta_pp':100*(b.loc[key,m]-a.loc[key,m]) for m in METRICS}))
    d=pd.DataFrame(deltas); cols=[f'{m}_delta_pp' for m in METRICS]
    save(d,out/'paired_method_deltas.csv'); save(aggregate(d,['before','after','test_load','subset'],cols),out/'paired_method_deltas_aggregate.csv')
    # Sensitivity relative to original, paired by identical model/seed/load.
    ds=[]
    for k,g in df.groupby(KEY):
        g=g.set_index('subset')
        for t in SUBSETS[1:]:
            ds.append(dict(zip(KEY,k),subset=t,**{f'{m}_delta_pp':100*(g.loc[t,m]-g.loc['original',m]) for m in METRICS}))
    d=pd.DataFrame(ds); save(d,out/'paired_subset_deltas.csv'); save(aggregate(d,['method','test_load','subset'],cols),out/'paired_subset_deltas_aggregate.csv')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path); ap.add_argument('--provenance-dir',type=Path); ap.add_argument('--audit-dir',type=Path)
    ap.add_argument('--cpu',action='store_true'); ap.add_argument('--preflight-only',action='store_true')
    a=ap.parse_args(); here=Path(__file__).resolve().parent
    root=(a.root or (here if (here/'processed').is_dir() else here.parent)).resolve()
    protocol_dir=root/'final_protocol'; out=protocol_dir/'sensitivity'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True)
    checks=[]; rows=[]; classrows=[]
    try:
        prov=latest(protocol_dir/'provenance','provenance_summary.txt',a.provenance_dir)
        audit=latest(protocol_dir/'audit','audit_summary.txt',a.audit_dir)
        print('Provenance:',prov,'\nAudit:',audit,'\nOutput:',out,flush=True)
        data,hashes,subsets=validate_data(root,prov)
        expected,cw,paths,model_hashes=preflight(root,audit)
        protocol_path=protocol_dir/'run_final_ablation.py'
        config=dict(root=str(root),provenance=str(prov),audit=str(audit),python=platform.python_version(),numpy=np.__version__,script_sha256=sha(Path(__file__)),protocol_sha256=sha(protocol_path),npz_hashes={str(l):hashes.loc[l,'sha256'] for l in LOADS},model_hashes=[dict(zip(KEY,k),sha256=h) for k,h in model_hashes.items()],metric_abs_tol=TOL,batch_size=64,methods=METHODS,seeds=SEEDS,loads=LOADS,subsets=SUBSETS,preflight_only=a.preflight_only)
        (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
        for name,df in subsets.items(): save(df,out/f'{name}_indices.csv')
        counts=[]
        for l,d in data.items():
            for t,idx in d['indices'].items():
                for c,cn in enumerate(CLASSES): counts.append(dict(load=l,subset=t,class_name=cn,n=int((d['y'][idx]==c).sum())))
        save(pd.DataFrame(counts),out/'subset_counts.csv')
        print('PREFLIGHT PASS: 4 NPZ, 100 model hashes, 15702 nonoverlap, 2480 balanced',flush=True)
        if a.preflight_only:
            (out/'summary.txt').write_text('PREFLIGHT_PASS_ONLY\nNo inference performed.\n'); return 0
        if a.cpu: os.environ['CUDA_VISIBLE_DEVICES']='-1'
        import tensorflow as tf
        sys.path.insert(0,str(protocol_dir)); import run_final_ablation as protocol
        require(Path(protocol.__file__).resolve()==protocol_path.resolve(),'Wrong protocol module')
        require(list(protocol.CLASS_NAMES)==CLASSES and protocol.BATCH_SIZE==64,'Protocol mismatch')
        gpus=tf.config.list_physical_devices('GPU')
        require(a.cpu or bool(gpus),'GPU unavailable. Restore WSL GPU environment or explicitly use --cpu.')
        for gpu in gpus: tf.config.experimental.set_memory_growth(gpu,True)
        tf.config.experimental.enable_op_determinism()
        config.update(tensorflow=tf.__version__,gpu_devices=[str(g) for g in gpus],cpu=a.cpu)
        (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
        pred_dir=out/'predictions'; pred_dir.mkdir()
        n=0
        for l in LOADS:
            d=data[l]; ds=protocol.load_npz(d['path']); y=d['y']
            require(np.array_equal(ds['y'],y) and np.array_equal(ds['window_start'],d['starts']) and np.array_equal(ds['source_file'],d['sources']),'Protocol data metadata differs')
            for m in METHODS:
                inputs=protocol.prepare_inputs(m,ds['X'])
                for s in SEEDS:
                    k=(m,s,l); ident=dict(zip(KEY,k)); tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(s)
                    require(sha(paths[k])==model_hashes[k],f'Model changed during run: {k}')
                    model=tf.keras.models.load_model(paths[k],compile=False)
                    require(model.count_params()==expected.loc[k,'parameter_count'],f'Parameter mismatch {k}')
                    probs=np.asarray(model.predict(inputs,batch_size=64,verbose=0))
                    require(probs.shape==(len(y),10) and np.isfinite(probs).all() and (probs>=0).all() and (probs<=1).all() and np.allclose(probs.sum(1),1,atol=1e-5,rtol=0),f'Invalid probabilities {k}')
                    p=probs.argmax(1); sc=scores(y,p); ref=expected.loc[k]
                    pr,rc,f1,support=precision_recall_fscore_support(y,p,labels=LABELS,zero_division=0)
                    old=cw.loc[k].loc[CLASSES,['precision','recall','f1_score','support']].to_numpy(float)
                    classdiff=float(np.max(np.abs(np.column_stack([pr,rc,f1,support])-old)))
                    diffs={f'{v}_abs_diff':abs(sc[v]-float(ref[v])) for v in METRICS[:-1]}
                    match=max([classdiff,*diffs.values()])<=TOL
                    checks.append(dict(**ident,**{f'actual_{v}':sc[v] for v in METRICS[:-1]},**{f'reference_{v}':ref[v] for v in METRICS[:-1]},**diffs,max_classwise_abs_diff=classdiff,match=match))
                    save(pd.DataFrame(checks),out/'reproduction_check.csv')
                    frame=pd.DataFrame(dict(**ident,sample_index=np.arange(len(y)),source_file=d['sources'],window_start=d['starts'],true_id=y,true_class=np.array(CLASSES)[y],predicted_id=p,predicted_class=np.array(CLASSES)[p],**{f'p_{c}':probs[:,i] for i,c in enumerate(CLASSES)}))
                    for t,idx in d['indices'].items():
                        mask=np.zeros(len(y),bool); mask[idx]=True; frame[f'in_{t}']=mask
                        yy=y[idx]; pp=p[idx]; rows.append(dict(**ident,subset=t,n_test=len(idx),**scores(yy,pp)))
                        a1,b1,c1,d1=precision_recall_fscore_support(yy,pp,labels=LABELS,zero_division=0)
                        classrows.extend(dict(**ident,subset=t,class_name=c,precision=a1[i],recall=b1[i],f1_score=c1[i],support=d1[i]) for i,c in enumerate(CLASSES))
                    save(frame,pred_dir/f'{m}_seed_{s}_load_{l}.csv')
                    n+=1; print(f'[{n}/100] {m} seed={s} L{l} Acc={sc["accuracy"]:.6f} F1={sc["macro_f1"]:.6f} match={match}',flush=True)
                    del model; tf.keras.backend.clear_session(); gc.collect()
        require(len(checks)==100 and all(r['match'] for r in checks),'Reproduction mismatch: inspect reproduction_check.csv. No formal sensitivity tables published.')
        summarize(rows,classrows,out)
        summary='REPRODUCTION_AND_SENSITIVITY_PASS\n100/100 runs match saved scalar and per-class metrics.\n300 run/subset metric rows; 3000 classwise rows.\nOriginal 18400; nonoverlap 15702; balanced 2480 unique windows across four loads.\nMetric agreement does not prove historical per-sample prediction identity (not saved in original training).\nSubsets are nested, not independent. Seeds are optimization repetitions, not independent bearings. Test-only sensitivity, no training-overlap correction or independent validation.\nNo training or existing data modifications.\n'
        (out/'summary.txt').write_text(summary,encoding='utf-8'); print(summary,'Output:',out,flush=True); return 0
    except Exception:
        (out/'summary.txt').write_text('REVIEW_REQUIRED_OR_FAILED\n'+traceback.format_exc(),encoding='utf-8')
        print('STOP: inspect',out/'summary.txt',file=sys.stderr); traceback.print_exc(); return 2


if __name__=='__main__': sys.exit(main())
