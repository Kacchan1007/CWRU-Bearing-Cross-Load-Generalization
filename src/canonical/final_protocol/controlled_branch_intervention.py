"""Phase 4C-1: frozen branch intervention, exploratory only.
Place alongside analyze_model_feature_spaces.py. No fitting, no test-based selection.
"""
import argparse, gc, json, os, traceback
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support
from inference_reproduction_and_sensitivity import (KEY, RUNS, CLASSES, SUBSETS, METRICS, require, sha, save, exact_keys, scores, aggregate)
from analyze_model_feature_spaces import passed_dir, preflight, same_manifest, extract_layers

DUAL = ['raw_fft','raw_fft_dc']
WEIGHTS = [0., .25, .5, .75, 1.25, 1.5, 2.]
# Exclude common zero: it is a bias-only classifier, not a useful scale control.
SETTINGS = [('baseline',1.,1.)] + [('raw',v,1.) for v in WEIGHTS] + [('fft',1.,v) for v in WEIGHTS] + [('common',v,v) for v in WEIGHTS if v>0]
TOL = 1e-4

def evaluate(y,p,baseline,indices,ident):
    rows=[]; classes=[]; shifts=[]; confusion=[]
    for subset,ii in indices.items():
        yy=y[ii]; pp=p[ii]; bb=baseline[ii]; sc=scores(yy,pp); ref=scores(yy,bb)
        key=dict(**ident,subset=subset)
        rows.append(dict(**key,n_test=len(ii),**sc,**{m+'_delta_pp':100*(sc[m]-ref[m]) for m in METRICS}))
        pr,rc,f1,n=precision_recall_fscore_support(yy,pp,labels=np.arange(10),zero_division=0)
        for c in range(10):
            classes.append(dict(**key,true_class=CLASSES[c],support=int(n[c]),precision=pr[c],recall=rc[c],f1=f1[c]))
        for c in [-1,*range(10)]:
            mask=np.ones(len(ii),bool) if c==-1 else yy==c
            a=bb[mask]==yy[mask]; b=pp[mask]==yy[mask]; n0=len(a); require(n0>0,'Empty support')
            fixed=int((~a&b).sum()); new=int((a&~b).sum()); stay=int((a&b).sum()); wrong=int((~a&~b).sum())
            require(fixed+new+stay+wrong==n0,'Transition conservation failed')
            delta=100*(fixed-new)/n0; require(abs(delta-100*(b.mean()-a.mean()))<1e-10,'Delta mismatch')
            shifts.append(dict(**key,true_class='ALL' if c==-1 else CLASSES[c],support=n0,fixed=fixed,new_error=new,stay_correct=stay,stay_wrong=wrong,fixed_pct=100*fixed/n0,new_error_pct=100*new/n0,delta_pp=delta,before_recall=float(a.mean()),after_recall=float(b.mean())))
        mat=np.bincount(10*yy+pp,minlength=100).reshape(10,10); require(mat.sum()==len(ii),'Confusion count mismatch')
        for c in range(10):
            for j in range(10): confusion.append(dict(**key,true_class=CLASSES[c],predicted_class=CLASSES[j],count=int(mat[c,j]),rate_pct=100*mat[c,j]/mat[c].sum()))
    return rows,classes,shifts,confusion

def make_head(tf,model,stages):
    # Replay the actual downstream layers in order, with dropout disabled.
    L=tf.keras.layers; layers=model.layers; tail=layers[layers.index(stages['concat'])+1:]
    # Do not assume topological order alone: check each input's producer.
    def producer(t):
        h=t._keras_history; return h.operation if hasattr(h,'operation') else h[0]
    prev=stages['concat']
    require(len(tail)==5,'Unexpected classification head length')
    require([type(x).__name__ for x in tail]==['Dense','Dropout','Dense','Dropout','Dense'],'Unexpected head types')
    for layer in tail:
        require(producer(layer.input)==prev,'Nonlinear head connectivity'); prev=layer
    require(prev==producer(model.output),'Head does not end at model output')
    inp=tf.keras.Input(shape=(256,),name='intervention_embedding'); x=inp
    for layer in tail:
        x=layer(x,training=False) if isinstance(layer,L.Dropout) else layer(x)
    return tf.keras.Model(inp,x)

def probabilities(p,n):
    require(p.shape==(n,10) and np.isfinite(p).all() and (p>=0).all() and (p<=1).all() and np.allclose(p.sum(1),1,atol=1e-5,rtol=0),'Invalid probabilities')

def plot_results(df,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plotdir=out/'plots'; plotdir.mkdir()
    for (m,l,t),g in df.groupby(['method','test_load','subset']):
        fig,axs=plt.subplots(1,3,figsize=(15,4),sharey=True)
        for ax,mode in zip(axs,['raw','fft','common']):
            h=g[g.intervention.isin([mode,'baseline'])].copy(); h['weight']=h.beta if mode=='fft' else h.alpha; h=h.sort_values('weight')
            for metric in ['accuracy','macro_f1']:
                ax.errorbar(h.weight,100*h[metric+'_mean'],yerr=100*h[metric+'_std'].fillna(0),marker='o',label=metric)
            ax.axvline(1,ls='--',color='gray'); ax.set_title(mode); ax.set_xlabel('Weight'); ax.grid(alpha=.2)
        axs[0].set_ylabel('Percent'); axs[0].legend(); fig.suptitle(f'{m} | L{l} | {t} | exploratory'); fig.tight_layout(); fig.savefig(plotdir/f'{m}_L{l}_{t}.png',dpi=140); plt.close(fig)

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path); ap.add_argument('--phase4b-dir',type=Path); ap.add_argument('--preflight-only',action='store_true'); ap.add_argument('--smoke',action='store_true'); ap.add_argument('--cpu',action='store_true'); ap.add_argument('--no-plots',action='store_true'); a=ap.parse_args()
    if a.cpu: os.environ['CUDA_VISIBLE_DEVICES']='-1'
    root=(a.root or Path(__file__).resolve().parent.parent).resolve(); base=root/'final_protocol'; out=base/'branch_intervention'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True)
    try:
        p4b=passed_dir(base/'feature_space_analysis','PHASE4B_PASS',a.phase4b_dir); cfg4=json.loads((p4b/'config.json').read_text()); p4a=Path(cfg4['phase4a']); require(sha(p4a/'signal_features.csv')==cfg4['signal_features_sha256'],'Signal feature version changed'); require(sha(base/'outputs'/'split_audit'/'split_assignment.csv')==cfg4['split_sha256'],'Split changed')
        data,preds,checks,manifest,paths,hashes,src,prof=preflight(root,base,p4a); require(src.resolve()==Path(cfg4['phase1c']).resolve(),'Phase 1C mismatch'); same_manifest(pd.read_csv(p4b/'prediction_manifest.csv'),manifest)
        r=pd.read_csv(p4b/'reproduction_check.csv'); exact_keys(r,KEY,RUNS,'Phase4B reproduction'); require(r['match'].eq(True).all(),'Phase4B reproduction failed')
        save(checks,out/'preflight_checks.csv'); save(manifest,out/'prediction_manifest.csv')
        config=dict(phase4b=str(p4b),phase1c=str(src),settings=SETTINGS,smoke=a.smoke,preflight_only=a.preflight_only,script_sha256=sha(Path(__file__)),model_hashes=[dict(zip(KEY,k),sha256=hashes[k]) for k in RUNS],probability_atol=TOL,exploratory=True); (out/'config.json').write_text(json.dumps(config,indent=2))
        print('PREFLIGHT PASS: 100 model hashes, 100 prediction files, 300 metric comparisons',flush=True)
        if a.preflight_only: (out/'summary.txt').write_text('PREFLIGHT_PASS_ONLY\n'); return 0
        import tensorflow as tf
        import run_final_ablation as protocol
        for gpu in tf.config.list_physical_devices('GPU'): tf.config.experimental.set_memory_growth(gpu,True)
        tf.keras.utils.set_random_seed(42); tf.config.experimental.enable_op_determinism(); config['tensorflow']=tf.__version__; (out/'config.json').write_text(json.dumps(config,indent=2))
        runs=[(m,42,0) for m in DUAL] if a.smoke else [k for k in RUNS if k[0] in DUAL]
        rows=[]; classes=[]; shifts=[]; confusion=[]; reproduction=[]; pred_dir=out/'predictions'; pred_dir.mkdir()
        for i,k in enumerate(runs,1):
            m,s,l=k; d=data[l]; y=d['y']; n=len(y); require(sha(paths[k])==hashes[k],'Model changed')
            model=tf.keras.models.load_model(paths[k],compile=False); stages=extract_layers(tf,model,m)
            probe=tf.keras.Model(model.input,[stages['raw_gap'].output,stages['fft_gap'].output,stages['concat'].output,model.output]); head=make_head(tf,model,stages)
            raw,fft,concat,p0=probe.predict(protocol.prepare_inputs(m,d['X']),batch_size=64,verbose=0)
            require(raw.shape==fft.shape==(n,128) and np.isfinite(raw).all() and np.isfinite(fft).all(),'Invalid embedding'); require(np.array_equal(np.concatenate([raw,fft],axis=1),concat),'Concat reconstruction mismatch')
            old=pd.read_csv(src/'predictions'/f'{m}_seed_{s}_load_{l}.csv').sort_values('sample_index')[[f'p_{c}' for c in CLASSES]].to_numpy(float)
            rebuilt=head.predict(concat,batch_size=64,verbose=0); probabilities(p0,n); probabilities(rebuilt,n)
            diff=float(np.max(np.abs(p0-old))); hd=float(np.max(np.abs(rebuilt-p0))); match=np.array_equal(p0.argmax(1),preds[k]) and np.array_equal(rebuilt.argmax(1),preds[k]) and diff<=TOL and hd<=TOL
            reproduction.append(dict(zip(KEY,k),probe_max_diff=diff,head_max_diff=hd,match=match)); save(pd.DataFrame(reproduction),out/'reproduction_check.csv'); require(match,f'Baseline reproduction failed {k}')
            baseline=rebuilt.argmax(1); all_probs=[]
            for mode,alpha,beta in SETTINGS:
                p=rebuilt if mode=='baseline' else head.predict(np.concatenate([raw*np.float32(alpha),fft*np.float32(beta)],axis=1),batch_size=64,verbose=0)
                probabilities(p,n); all_probs.append(p.astype(np.float32)); ident=dict(zip(KEY,k),intervention=mode,alpha=alpha,beta=beta)
                rr,cc,ss,cm=evaluate(y,p.argmax(1),baseline,d['indices'],ident); rows.extend(rr); classes.extend(cc); shifts.extend(ss); confusion.extend(cm)
            np.savez_compressed(pred_dir/f'{m}_seed_{s}_load_{l}.npz',probabilities=np.stack(all_probs),sample_index=np.arange(n),true_id=y,source_file=d['sources'].astype(str),window_start=d['starts'],class_names=np.array(CLASSES),intervention=np.array([x[0] for x in SETTINGS]),alpha=np.array([x[1] for x in SETTINGS]),beta=np.array([x[2] for x in SETTINGS]),**{f'indices_{t}':d['indices'][t] for t in SUBSETS})
            print(f'[{i}/{len(runs)}] {m} seed={s} L{l}: {len(SETTINGS)} settings, baseline max diff={diff:.3g}, head diff={hd:.3g}',flush=True)
            del model,probe,head,raw,fft,concat,p0,rebuilt,all_probs; tf.keras.backend.clear_session(); gc.collect()
        df=pd.DataFrame(rows); cf=pd.DataFrame(classes); sf=pd.DataFrame(shifts); cm=pd.DataFrame(confusion); keys=KEY+['intervention','alpha','beta','subset']; expected=[(*k,*v,t) for k in runs for v in SETTINGS for t in SUBSETS]
        exact_keys(df,keys,expected,'intervention metrics'); exact_keys(cf,keys+['true_class'],[(*k,c) for k in expected for c in CLASSES],'classwise'); exact_keys(sf,keys+['true_class'],[(*k,c) for k in expected for c in ['ALL',*CLASSES]],'shifts'); exact_keys(cm,keys+['true_class','predicted_class'],[(*k,c,j) for k in expected for c in CLASSES for j in CLASSES],'confusion')
        gkeys=['method','test_load','intervention','alpha','beta','subset']; metrics=METRICS+[m+'_delta_pp' for m in METRICS]; ag=aggregate(df,gkeys,metrics)
        for name,table in [('intervention_all_runs',df),('intervention_aggregate',ag),('classwise_all_runs',cf),('classwise_aggregate',aggregate(cf,gkeys+['true_class'],['precision','recall','f1','support'])),('paired_shifts_all_runs',sf),('paired_shifts_aggregate',aggregate(sf,gkeys+['true_class'],['fixed_pct','new_error_pct','delta_pp','before_recall','after_recall','support'])),('confusion_aggregate',aggregate(cm,gkeys+['true_class','predicted_class'],['count','rate_pct']))]: save(table,out/(name+'.csv'))
        if not a.smoke:
            overall=df.groupby(['method','seed','intervention','alpha','beta','subset'])[metrics].mean().reset_index(); save(aggregate(overall,['method','intervention','alpha','beta','subset'],metrics),out/'overall_equal_load_aggregate.csv')
        # Across-seed paired effect consistency, not independent observations or tests.
        consistency=sf.groupby(gkeys+['true_class']).delta_pp.agg(n_seeds='size',positive_seeds=lambda x:int((x>1e-10).sum()),negative_seeds=lambda x:int((x< -1e-10).sum()),zero_seeds=lambda x:int((abs(x)<=1e-10).sum()),min_delta_pp='min',max_delta_pp='max').reset_index(); save(consistency,out/'seed_consistency.csv')
        if not a.no_plots: plot_results(ag,out)
        marker='SMOKE_PASS_ONLY' if a.smoke else 'PHASE4C1_PASS'; (out/'summary.txt').write_text(f'{marker}\n{len(runs)} models; {len(SETTINGS)} settings; {len(df)} run/subset rows; {len(cf)} classwise rows; {len(sf)} shift rows.\nFrozen weights; baseline verified against Phase 1C. Exploratory held-out-load reuse; no weight selection or new generalization claim. Scaling can move embeddings out of training distribution. Zero branch is not a separately trained model. Seeds and nested subsets not independent.\n'); print(marker,out,flush=True); return 0
    except Exception:
        (out/'summary.txt').write_text('FAIL\n'+traceback.format_exc()); traceback.print_exc(); return 1

if __name__=='__main__': raise SystemExit(main())
