"""Phase 4C-2B: train 60 reusable two-load CNNs and cache unseen-load predictions.
Place in final_protocol beside run_final_ablation.py and prior analysis scripts.
No fusion policy fitting here. Each outer fold may consume only its manifest rows.
"""
import argparse, gc, itertools, json, os, platform, sys, time, traceback
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.special import softmax
from inference_reproduction_and_sensitivity import (LOADS, SEEDS, CLASSES, SUBSETS, require, sha, validate_data, scores)

METHODS = ['fft_only_dc', 'raw_fft_dc']
PAIRS = list(itertools.combinations(LOADS, 2))

def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)

def write_csv(path, rows):
    tmp = path.with_suffix(path.suffix + '.tmp')
    pd.DataFrame(rows).to_csv(tmp, index=False, encoding='utf-8-sig')
    tmp.replace(path)

def passed(parent, marker, explicit=None):
    choices = [explicit.resolve()] if explicit else sorted(parent.glob('*'), reverse=True)
    for p in choices:
        f = p/'summary.txt'
        if f.is_file() and f.read_text(encoding='utf-8').splitlines()[0] == marker:
            return p
    raise RuntimeError(f'No {marker} in {parent}')

def fold_manifest(pairs, methods, seeds):
    rows=[]
    for outer in LOADS:
        for inner in LOADS:
            if inner==outer: continue
            train=tuple(l for l in LOADS if l not in (outer,inner))
            if train not in pairs: continue
            for m,s in itertools.product(methods,seeds):
                key=f'train_{train[0]}_{train[1]}/{m}/seed_{s}'
                rows.append(dict(outer_test_load=outer,inner_heldout_load=inner,train_load_1=train[0],train_load_2=train[1],method=m,seed=s,model_path=f'models/{key}/best_model.keras',prediction_path=f'models/{key}/unseen_load_{inner}.npz'))
    return rows

def check_splits(data, splitpath):
    split=pd.read_csv(splitpath)
    keys=['load','source_file','window_start']
    require(len(split)==18400 and not split.duplicated(keys).any(),'Invalid formal split')
    for l,d in data.items():
        f=pd.DataFrame(dict(load=l,source_file=d['sources'],window_start=d['starts'],sample_index=np.arange(len(d['y']))))
        j=f.merge(split,on=keys,validate='one_to_one',sort=False)
        require(len(j)==len(f) and np.array_equal(j.sample_index,f.sample_index),'Split alignment failed')
        require(np.array_equal(j.label_id,d['y']) and np.array_equal(j.class_name,np.array(CLASSES)[d['y']]),'Split labels mismatch')
        assignment=np.full(len(f),'gap',dtype='<U5')
        for src in np.unique(d['sources']):
            ii=np.flatnonzero(d['sources']==src); st=d['starts'][ii]; span=st.max()-st.min()
            assignment[ii[st<=st.min()+.70*span]]='train'; assignment[ii[st>=st.min()+.80*span]]='val'
            tr=st[assignment[ii]=='train']; va=st[assignment[ii]=='val']
            require(len(tr)>0 and len(va)>0 and tr.max()+1024<=va.min(),'Raw train/val overlap')
        require(np.array_equal(assignment,j.assignment),'Formal split differs')
        d['assignment']=assignment
        for role in ('train','val'):
            require(np.array_equal(np.unique(d['y'][assignment==role]),np.arange(10)),f'Missing class L{l} {role}')
    return split

def extract(tf,protocol,model,method,d,X,load,path):
    from analyze_model_feature_spaces import extract_layers
    stages=extract_layers(tf,model,method)
    classifier=model.layers[-1]
    require(isinstance(classifier,tf.keras.layers.Dense),'Expected Dense classifier')
    probe=tf.keras.Model(model.inputs,[g.output for g in stages.values()]+[classifier.input,model.output])
    inputs=protocol.prepare_inputs(method,X)
    vals=probe.predict(inputs,batch_size=protocol.BATCH_SIZE,verbose=0)
    embeds=dict(zip(stages,vals[:-2])); head_input,p=vals[-2:]
    # At inference dropout is inactive. Recover actual pre-softmax affine outputs.
    weights=classifier.get_weights(); require(len(weights)==2,'Unexpected classifier weights')
    logits=(head_input @ weights[0]+weights[1]).astype(np.float32)
    q=model.predict(inputs,batch_size=protocol.BATCH_SIZE,verbose=0)
    for v in [*embeds.values(),head_input,logits,p,q]: require(np.isfinite(v).all() and len(v)==len(d['y']),'Invalid embedding/output')
    require(p.shape==(len(d['y']),10) and (p>=0).all() and (p<=1).all() and np.max(abs(p.sum(1)-1))<1e-5,'Invalid probabilities')
    require(np.max(abs(p-q))<=1e-4 and np.array_equal(p.argmax(1),q.argmax(1)),'Probe prediction mismatch')
    require(np.max(abs(softmax(logits,axis=1)-p))<=1e-4,'Logit reconstruction mismatch')
    if method=='raw_fft_dc': require(np.array_equal(np.concatenate([embeds['raw_gap'],embeds['fft_gap']],axis=1),embeds['concat']),'Concat mismatch')
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,load=np.int64(load),true_id=d['y'],sample_index=np.arange(len(d['y'])),source_file=d['sources'].astype(str),window_start=d['starts'],class_names=np.array(CLASSES),probabilities=p,logits=logits,**embeds,**{f'indices_{t}':d['indices'][t] for t in SUBSETS})
    tmp.replace(path)
    return [dict(unseen_load=load,subset=t,n=len(ii),**scores(d['y'][ii],p[ii].argmax(1))) for t,ii in d['indices'].items()]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path); ap.add_argument('--phase4c2a-dir',type=Path)
    modes=ap.add_mutually_exclusive_group(); modes.add_argument('--preflight-only',action='store_true'); modes.add_argument('--smoke',action='store_true')
    ap.add_argument('--cpu',action='store_true'); ap.add_argument('--resume',type=Path,help='Existing formal run directory, not smoke/preflight')
    args=ap.parse_args(); require(not args.resume or not(args.smoke or args.preflight_only),'Resume is formal only')
    if args.cpu: os.environ['CUDA_VISIBLE_DEVICES']='-1'
    root=(args.root or Path(__file__).resolve().parent.parent).resolve(); base=root/'final_protocol'
    parent=base/'inner_lolo'; parent.mkdir(parents=True,exist_ok=True)
    out=args.resume.resolve() if args.resume else parent/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if args.resume: require(out.parent==parent.resolve() and (out/'config.json').is_file(),'Invalid resume directory')
    else: out.mkdir()
    print('OUTPUT:',out,flush=True)
    # Linux/WSL advisory lock; released automatically even on interruption.
    import fcntl
    lock=(out/'run.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        old=json.loads((out/'config.json').read_text()) if args.resume else None
        p=passed(base/'validation_fusion','PHASE4C2A_PASS',Path(old['phase4c2a']) if old else args.phase4c2a_dir)
        c=json.loads((p/'config.json').read_text()); src=Path(c['phase1c']); cfg=json.loads((src/'config.json').read_text())
        require((src/'summary.txt').read_text().splitlines()[0]=='REPRODUCTION_AND_SENSITIVITY_PASS','Phase 1C not passed')
        protocol_path=base/'run_final_ablation.py'; splitpath=base/'outputs'/'split_audit'/'split_assignment.csv'
        require(sha(protocol_path)==cfg['protocol_sha256'],'Formal protocol changed')
        require(sha(splitpath)==c['split_sha256'],'Formal split changed')
        data,hashes,_=validate_data(root,Path(cfg['provenance']))
        require({str(l):str(hashes.loc[l,'sha256']) for l in LOADS}==cfg['npz_hashes'],'NPZ differs from Phase 1C')
        check_splits(data,splitpath)
        pairs=[(1,2)] if args.smoke else PAIRS; seeds=[42] if args.smoke else SEEDS
        folds=fold_manifest(pairs,METHODS,seeds)
        require(len(folds)==(4 if args.smoke else 120),'Fold count mismatch')
        config=dict(phase4c2a=str(p),phase1c=str(src),protocol_sha256=sha(protocol_path),split_sha256=sha(splitpath),npz_hashes=cfg['npz_hashes'],script_sha256=sha(Path(__file__)),helper_hashes={n:sha(base/n) for n in ['inference_reproduction_and_sensitivity.py','analyze_model_feature_spaces.py']},methods=METHODS,seeds=seeds,train_pairs=[list(x) for x in pairs],epochs=3 if args.smoke else 50,batch_size=64,learning_rate=.001,early_stopping_patience=8,lr_patience=3,cpu=args.cpu,smoke=args.smoke,preflight_only=args.preflight_only,python=platform.python_version(),numpy=np.__version__,policy='Only two training loads contribute to fit or early stopping. Both unseen loads cached separately; use fold_manifest to exclude outer test from policy fitting.')
        if old: require(all(old.get(k)==v for k,v in config.items()),'Resume configuration or source changed')
        else: write_json(out/'config.json',config)
        write_csv(out/'fold_manifest.csv',folds)
        print('PREFLIGHT PASS: 4 NPZ hashes, blocked split, fold mapping',flush=True)
        if args.preflight_only:
            (out/'summary.txt').write_text('PREFLIGHT_PASS_ONLY\n'); return 0
        import tensorflow as tf
        sys.path.insert(0,str(base)); import run_final_ablation as protocol
        require(Path(protocol.__file__).resolve()==protocol_path.resolve(),'Wrong protocol module')
        require(protocol.CLASS_NAMES==CLASSES and protocol.SEEDS==SEEDS and protocol.EPOCHS==50 and protocol.BATCH_SIZE==64 and protocol.LEARNING_RATE==.001 and protocol.EARLY_STOPPING_PATIENCE==8 and protocol.LR_PATIENCE==3 and protocol.VAL_MONITOR=='val_loss','Training settings mismatch')
        gpus=tf.config.list_physical_devices('GPU'); require(args.cpu or bool(gpus),'GPU unavailable; fix WSL environment or use --cpu')
        for gpu in gpus: tf.config.experimental.set_memory_growth(gpu,True)
        tf.config.experimental.enable_op_determinism()
        config.update(tensorflow=tf.__version__,keras=tf.keras.__version__,devices=[str(x) for x in gpus])
        if old and 'tensorflow' in old: require(old==config,'Resume runtime changed')
        write_json(out/'config.json',config)
        datasets=protocol.load_all_datasets(root/'processed')
        for l,d in data.items():
            ds=datasets[l]; require(np.array_equal(ds['y'],d['y']) and np.array_equal(ds['source_file'],d['sources']) and np.array_equal(ds['window_start'],d['starts']),'Protocol metadata mismatch')
        jobs=list(itertools.product(pairs,METHODS,seeds)); all_metrics=[]; inventory=[]
        (out/'summary.txt').write_text('RUNNING\n')
        for num,(pair,m,s) in enumerate(jobs,1):
            key=f'train_{pair[0]}_{pair[1]}/{m}/seed_{s}'; run=out/'models'/key; run.mkdir(parents=True,exist_ok=True)
            ident=dict(train_load_1=pair[0],train_load_2=pair[1],method=m,seed=s)
            done=run/'complete.json'; unseen=[l for l in LOADS if l not in pair]
            if done.exists():
                record=json.loads(done.read_text()); require(record['identity']==ident,'Resume identity mismatch')
                for name,h in record['hashes'].items(): require(sha(run/name)==h,f'Completed artifact changed: {run/name}')
                require(set(record['hashes'])=={'best_model.keras','training_history.csv','split_assignment.csv','split_audit.csv',*(f'unseen_load_{l}.npz' for l in unseen)},'Incomplete artifact manifest')
                print(f'[{num}/{len(jobs)}] SKIP verified {key}',flush=True)
            else:
                print(f'[{num}/{len(jobs)}] TRAIN {key} | unseen {unseen}',flush=True)
                tf.keras.backend.clear_session(); protocol.set_seed(s)
                audit=[]; assignment=[]; split=protocol.build_split_for_training_loads(datasets,list(pair),audit,assignment); protocol.verify_global_split(split)
                require(np.array_equal(split['assignment'],np.concatenate([data[l]['assignment'] for l in pair])),'Inner split differs from frozen split')
                require(set(split['load_id'])==set(pair),'Unexpected training load')
                write_csv(run/'split_audit.csv',audit); write_csv(run/'split_assignment.csv',assignment)
                tr=split['train_idx']; va=split['val_idx']; X=protocol.prepare_inputs(m,split['X']); y=split['y']
                model=protocol.build_model_for_method(m); modelpath=run/'best_model.keras'
                expected=102346 if m=='fft_only_dc' else 219786; require(model.count_params()==expected,'Model parameter mismatch')
                # An incomplete job is retrained from its original seed, never resumed from stale best weights.
                if modelpath.exists(): modelpath.unlink()
                start=time.monotonic()
                hist=model.fit(protocol.slice_inputs(X,tr),y[tr],validation_data=(protocol.slice_inputs(X,va),y[va]),epochs=config['epochs'],batch_size=64,shuffle=True,callbacks=protocol.make_callbacks(modelpath),verbose=2)
                elapsed=time.monotonic()-start; h=pd.DataFrame(hist.history); require(len(h)>0 and np.isfinite(h.select_dtypes(include='number')).all().all(),'Nonfinite training history')
                write_csv(run/'training_history.csv',h); del model,X,split; tf.keras.backend.clear_session(); gc.collect()
                model=tf.keras.models.load_model(modelpath,compile=False); metrics=[]
                for l in unseen: metrics.extend(extract(tf,protocol,model,m,data[l],datasets[l]['X'],l,run/f'unseen_load_{l}.npz'))
                files=['best_model.keras','training_history.csv','split_assignment.csv','split_audit.csv']+[f'unseen_load_{l}.npz' for l in unseen]
                record=dict(identity=ident,hashes={n:sha(run/n) for n in files},metrics=metrics,n_train=len(tr),n_val=len(va),parameters=expected,epochs_ran=len(h),best_epoch=int(h.val_loss.argmin()+1),best_val_loss=float(h.val_loss.min()),training_seconds=elapsed)
                write_json(done,record); del model; tf.keras.backend.clear_session(); gc.collect()
            inventory.append(dict(**ident,**{k:record[k] for k in ('n_train','n_val','parameters','epochs_ran','best_epoch','best_val_loss','training_seconds')},model_sha256=record['hashes']['best_model.keras']))
            all_metrics.extend(dict(**ident,**r) for r in record['metrics'])
            write_csv(out/'model_inventory.csv',inventory); write_csv(out/'unseen_metrics_all_runs.csv',all_metrics)
            print(f'[{num}/{len(jobs)}] COMPLETE {key}',flush=True)
        require(len(inventory)==len(jobs) and len(all_metrics)==len(jobs)*2*3,'Incomplete output')
        for r in folds: require((out/r['prediction_path']).is_file() and (out/r['model_path']).is_file(),'Missing mapped artifact')
        df=pd.DataFrame(all_metrics); cols=['accuracy','macro_f1','macro_precision','macro_recall','weighted_f1','balanced_accuracy']
        agg=df.groupby(['train_load_1','train_load_2','method','unseen_load','subset'])[cols].agg(['mean','std']); agg.columns=['_'.join(x) for x in agg.columns]; write_csv(out/'unseen_metrics_aggregate.csv',agg.reset_index())
        marker='SMOKE_PASS_ONLY' if args.smoke else 'PHASE4C2B_PASS'
        msg=f'{marker}\n{len(jobs)} trained models; {len(jobs)*2} unseen prediction files; {len(folds)} fold mappings; {len(all_metrics)} metric rows.\nNo fusion policy fitted. Reused outer loads are not independent external validation. Embedding coordinates differ across models/seeds; do not pool raw coordinates blindly.\n'
        (out/'summary.txt').write_text(msg); print(msg,flush=True); return 0
    except BaseException:
        (out/'summary.txt').write_text('FAIL_OR_INTERRUPTED\n'+traceback.format_exc()); raise
    finally: lock.close()

if __name__=='__main__': sys.exit(main())
