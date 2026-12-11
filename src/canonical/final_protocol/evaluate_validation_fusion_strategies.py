"""Phase 4C-2A: validation-only fusion selection, frozen CNNs.
Place beside controlled_branch_intervention.py in final_protocol.
Exploratory: blocked validation was used for early stopping; outer loads previously inspected.
"""
import argparse, gc, json, os, traceback
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.optimize import minimize_scalar
from inference_reproduction_and_sensitivity import (RUNS, KEY, CLASSES, LOADS, SEEDS, SUBSETS, METRICS, require, sha, save, scores, aggregate, exact_keys)
from analyze_model_feature_spaces import passed_dir, preflight, same_manifest, extract_layers
from controlled_branch_intervention import SETTINGS, TOL, make_head, probabilities, evaluate

A='fft_only_dc'; B='raw_fft_dc'
GRID=np.linspace(0,1,21)
STRATEGIES=['fft_dc','original_fusion','fixed_feature','equal_probability','weighted_probability','confidence','calibrated_confidence']

def calibrated(p,t):
    return softmax(np.log(np.clip(p.astype(np.float64),1e-30,1))/t,axis=1)

def nll(y,p):
    return float(-np.log(np.clip(p[np.arange(len(y)),y],1e-30,1)).mean())

def temperature(y,p):
    opt=minimize_scalar(lambda logt:nll(y,calibrated(p,np.exp(logt))),bounds=(np.log(.05),np.log(20)),method='bounded')
    require(opt.success and np.isfinite(opt.fun),'Temperature optimization failed')
    t=float(np.exp(opt.x))
    return t if nll(y,calibrated(p,t))<nll(y,p) else 1.

def choose(a,b):
    return np.where((a.max(1)>=b.max(1))[:,None],a,b)

def select(y,a,bs):
    # Only validation inputs enter this function. Ties favor baseline or equal averaging.
    b=bs[0]; rows=[]
    for i,p in enumerate(bs): rows.append(dict(kind='feature',candidate=i,**scores(y,p.argmax(1))))
    for i,w in enumerate(GRID): rows.append(dict(kind='probability',candidate=i,**scores(y,(w*a+(1-w)*b).argmax(1))))
    def rank(r,center): return (round(r['macro_f1'],12),round(r['accuracy'],12),-abs(r['candidate']-center),-r['candidate'])
    fi=max([r for r in rows if r['kind']=='feature'],key=lambda r:(round(r['macro_f1'],12),round(r['accuracy'],12),-sum(abs(x-1) for x in SETTINGS[r['candidate']][1:]),-r['candidate']))['candidate']
    wi=max([r for r in rows if r['kind']=='probability'],key=lambda r:rank(r,10))['candidate']
    return dict(feature_index=int(fi),probability_weight=float(GRID[wi]),temperature_fft=temperature(y,a),temperature_fusion=temperature(y,b)),rows

def apply(a,bs,params):
    b=bs[0]; w=params['probability_weight']
    return dict(zip(STRATEGIES,[a,b,bs[params['feature_index']],.5*a+.5*b,w*a+(1-w)*b,choose(a,b),choose(calibrated(a,params['temperature_fft']),calibrated(b,params['temperature_fusion']))]))

def calibration_metrics(y,p):
    conf=p.max(1); ok=p.argmax(1)==y; bins=np.minimum((conf*15).astype(int),14)
    ece=sum(float((bins==i).mean())*abs(float(conf[bins==i].mean())-float(ok[bins==i].mean())) for i in range(15) if (bins==i).any())
    return dict(nll=nll(y,p),brier=float(np.mean(np.sum((p-np.eye(10)[y])**2,axis=1))),ece15=ece)

def infer(tf,protocol,model,m,X,all_settings):
    if m==A:
        p=model.predict(protocol.prepare_inputs(m,X),batch_size=64,verbose=0); probabilities(p,len(X)); return [p]
    stages=extract_layers(tf,model,m)
    probe=tf.keras.Model(model.input,[stages['raw_gap'].output,stages['fft_gap'].output,stages['concat'].output,model.output]); head=make_head(tf,model,stages)
    raw,fft,cat,p=probe.predict(protocol.prepare_inputs(m,X),batch_size=64,verbose=0)
    require(np.array_equal(np.concatenate([raw,fft],1),cat),'Concat order mismatch')
    rebuilt=head.predict(cat,batch_size=64,verbose=0); probabilities(p,len(X)); probabilities(rebuilt,len(X))
    require(np.max(abs(p-rebuilt))<=TOL and np.array_equal(p.argmax(1),rebuilt.argmax(1)),'Head reproduction failed')
    result=[p]
    for _,a,b in all_settings:
        q=head.predict(np.concatenate([raw*np.float32(a),fft*np.float32(b)],1),batch_size=64,verbose=0); probabilities(q,len(X)); result.append(q)
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path); ap.add_argument('--phase4c-dir',type=Path); ap.add_argument('--preflight-only',action='store_true'); ap.add_argument('--smoke',action='store_true'); ap.add_argument('--cpu',action='store_true'); args=ap.parse_args()
    if args.cpu: os.environ['CUDA_VISIBLE_DEVICES']='-1'
    root=(args.root or Path(__file__).resolve().parent.parent).resolve(); base=root/'final_protocol'; out=base/'validation_fusion'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True)
    try:
        p4c=passed_dir(base/'branch_intervention','PHASE4C1_PASS',args.phase4c_dir); c4c=json.loads((p4c/'config.json').read_text()); p4b=Path(c4c['phase4b']); c4b=json.loads((p4b/'config.json').read_text()); p4a=Path(c4b['phase4a']); require(sha(p4a/'signal_features.csv')==c4b['signal_features_sha256'],'Signal features changed')
        splitpath=base/'outputs'/'split_audit'/'split_assignment.csv'; require(sha(splitpath)==c4b['split_sha256'],'Split changed')
        data,preds,checks,manifest,paths,hashes,src,_=preflight(root,base,p4a); require(src.resolve()==Path(c4c['phase1c']).resolve(),'Phase 1C mismatch'); same_manifest(pd.read_csv(p4c/'prediction_manifest.csv'),manifest)
        require(c4c['settings']==[list(x) for x in SETTINGS],'Settings changed'); require({tuple(r[k] for k in KEY):r['sha256'] for r in c4c['model_hashes']}==hashes,'Model hashes changed')
        r=pd.read_csv(p4c/'reproduction_check.csv'); exact_keys(r,KEY,[k for k in RUNS if k[0] in ('raw_fft','raw_fft_dc')],'Phase4C reproduction'); require(r.match.eq(True).all(),'Phase4C reproduction failed')
        split=pd.read_csv(splitpath); val={}
        for l,d in data.items():
            frame=pd.DataFrame(dict(load=l,source_file=d['sources'],window_start=d['starts'])); j=frame.merge(split,on=['load','source_file','window_start'],validate='one_to_one',sort=False); ii=np.flatnonzero(j.assignment.eq('val')); require(len(ii)>0 and np.array_equal(np.unique(d['y'][ii]),np.arange(10)),'Invalid validation support'); val[l]=ii
        save(checks,out/'preflight_checks.csv'); save(manifest,out/'prediction_manifest.csv'); config=dict(phase4c=str(p4c),phase1c=str(src),split_sha256=sha(splitpath),script_sha256=sha(Path(__file__)),strategies=STRATEGIES,feature_settings=SETTINGS,probability_grid=GRID.tolist(),temperature_bounds=[.05,20],selection='validation macro_f1 then accuracy then proximity to default',exploratory=True,smoke=args.smoke,preflight_only=args.preflight_only); (out/'config.json').write_text(json.dumps(config,indent=2)); print('PREFLIGHT PASS',flush=True)
        if args.preflight_only: (out/'summary.txt').write_text('PREFLIGHT_PASS_ONLY\n'); return 0
        import tensorflow as tf
        import run_final_ablation as protocol
        for gpu in tf.config.list_physical_devices('GPU'): tf.config.experimental.set_memory_growth(gpu,True)
        tf.keras.utils.set_random_seed(42); tf.config.experimental.enable_op_determinism()
        config['tensorflow']=tf.__version__; (out/'config.json').write_text(json.dumps(config,indent=2))
        pairs=[(42,0)] if args.smoke else [(s,l) for s in SEEDS for l in LOADS]
        params_rows=[]; candidates=[]; validation=[]; reproduction=[]; rows=[]; classes=[]; shifts=[]; confusion=[]; oracle=[]; pred_dir=out/'predictions'; pred_dir.mkdir(); lockdir=out/'locked_parameters'; lockdir.mkdir()
        for i,(s,l) in enumerate(pairs,1):
            vl=[v for v in LOADS if v!=l]; Xv=np.concatenate([data[v]['X'][val[v]] for v in vl]); yv=np.concatenate([data[v]['y'][val[v]] for v in vl]); d=data[l]; y=d['y']; ident=dict(seed=s,test_load=l)
            # Fit the policy on validation only, then persist the lock BEFORE test inference.
            vp=[]
            for m in (A,B):
                k=(m,s,l); require(sha(paths[k])==hashes[k],'Model changed'); model=tf.keras.models.load_model(paths[k],compile=False); vp.append(infer(tf,protocol,model,m,Xv,SETTINGS[1:])); del model; tf.keras.backend.clear_session(); gc.collect()
            params,grid=select(yv,vp[0][0],vp[1]); params.update(ident,validation_loads=vl,n_val=len(yv)); (lockdir/f'seed_{s}_load_{l}.json').write_text(json.dumps(params,indent=2)); params_rows.append(dict(params,alpha=SETTINGS[params['feature_index']][1],beta=SETTINGS[params['feature_index']][2])); candidates.extend(dict(**ident,**r) for r in grid)
            for name,p in apply(vp[0][0],vp[1],params).items(): validation.append(dict(**ident,strategy=name,n_val=len(yv),**scores(yv,p.argmax(1)),**calibration_metrics(yv,p)))
            tp=[]
            for m in (A,B):
                k=(m,s,l); require(sha(paths[k])==hashes[k],'Model changed'); model=tf.keras.models.load_model(paths[k],compile=False); chosen=[] if m==A or params['feature_index']==0 else [SETTINGS[params['feature_index']]]; p=infer(tf,protocol,model,m,d['X'],chosen); old=pd.read_csv(src/'predictions'/f'{m}_seed_{s}_load_{l}.csv').sort_values('sample_index')[[f'p_{c}' for c in CLASSES]].to_numpy(float); diff=float(np.max(abs(p[0]-old))); match=diff<=TOL and np.array_equal(p[0].argmax(1),preds[k]); reproduction.append(dict(zip(KEY,k),max_diff=diff,match=match)); require(match,f'Baseline mismatch {k}'); tp.append(p); del model; tf.keras.backend.clear_session(); gc.collect()
            # Only the selected feature setting is inferred on test; no test grid search.
            bs=[tp[1][0]]*len(SETTINGS); bs[params['feature_index']]=tp[1][-1]; results=apply(tp[0][0],bs,params); baseline=results['original_fusion'].argmax(1)
            for name,p in results.items():
                probabilities(p,len(y)); rr,cc,ss,cm=evaluate(y,p.argmax(1),baseline,d['indices'],dict(**ident,strategy=name));
                for row in rr:
                    ii=d['indices'][row['subset']]; row.update(calibration_metrics(y[ii],p[ii]))
                rows.extend(rr); classes.extend(cc); shifts.extend(ss); confusion.extend(cm)
            for t,ii in d['indices'].items():
                good=(tp[0][0].argmax(1)==y)|(baseline==y); oracle.append(dict(**ident,subset=t,oracle_accuracy=float(good[ii].mean())))
            np.savez_compressed(pred_dir/f'seed_{s}_load_{l}.npz',strategy=np.array(STRATEGIES),probabilities=np.stack([results[n] for n in STRATEGIES]),true_id=y,sample_index=np.arange(len(y)),source_file=d['sources'].astype(str),window_start=d['starts'],class_names=np.array(CLASSES),**{f'indices_{t}':d['indices'][t] for t in SUBSETS})
            print(f'[{i}/{len(pairs)}] seed={s} L{l} | locked alpha,beta={SETTINGS[params["feature_index"]][1:]} | w={params["probability_weight"]:.2f}',flush=True)
        df=pd.DataFrame(rows); cf=pd.DataFrame(classes); sf=pd.DataFrame(shifts); cm=pd.DataFrame(confusion); keys=['test_load','strategy','subset']; vals=METRICS+[m+'_delta_pp' for m in METRICS]+['nll','brier','ece15']; expected=[(s,l,n,t) for s,l in pairs for n in STRATEGIES for t in SUBSETS]; exact_keys(df,['seed',*keys],expected,'test results')
        for name,table in [('selected_parameters',pd.DataFrame(params_rows)),('validation_candidates',pd.DataFrame(candidates)),('validation_metrics',pd.DataFrame(validation)),('reproduction_check',pd.DataFrame(reproduction)),('fusion_all_runs',df),('fusion_aggregate',aggregate(df,keys,vals)),('classwise_all_runs',cf),('classwise_aggregate',aggregate(cf,keys+['true_class'],['precision','recall','f1','support'])),('paired_shifts_all_runs',sf),('paired_shifts_aggregate',aggregate(sf,keys+['true_class'],['fixed_pct','new_error_pct','delta_pp'])),('confusion_aggregate',aggregate(cm,keys+['true_class','predicted_class'],['count','rate_pct'])),('oracle_per_seed',pd.DataFrame(oracle))]: save(table,out/(name+'.csv'))
        if not args.smoke:
            eq=df.groupby(['seed','strategy','subset'])[vals].mean().reset_index(); save(aggregate(eq,['strategy','subset'],vals),out/'overall_equal_load_aggregate.csv')
        marker='SMOKE_PASS_ONLY' if args.smoke else 'PHASE4C2A_PASS'; (out/'summary.txt').write_text(f'{marker}\n{len(pairs)} model pairs; {len(df)} test metric rows.\nFrozen CNNs. Selection on existing blocked validation only, per seed and outer load. Validation reused from early stopping; outer loads previously inspected. No independent generalization claim. Oracle is diagnostic only.\n'); print(marker,out,flush=True); return 0
    except Exception:
        (out/'summary.txt').write_text('FAIL\n'+traceback.format_exc()); traceback.print_exc(); return 1

if __name__=='__main__': raise SystemExit(main())
