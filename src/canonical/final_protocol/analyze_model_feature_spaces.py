"""Phase 4B: frozen-model representation audit. No fit() or weight updates.
Place alongside run_final_ablation.py in final_protocol/.
"""
import argparse, gc, json, os, sys, traceback
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples
from sklearn.neighbors import NearestNeighbors
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from inference_reproduction_and_sensitivity import (METHODS, SEEDS, LOADS, CLASSES, RUNS, KEY, SUBSETS, PAIRS, require, sha, save, exact_keys)
from analyze_final_confusion_and_error_shifts import load_inputs

FOCUS=['Ball_014','IR_014','OR_014']
FOCUS_PAIRS=[('Ball_014','IR_014'),('IR_014','IR_021'),('OR_014','Ball_021')]
FEATURES=['abs_mean','ac_rms','kurtosis_pearson','dc_energy_ratio','spectral_centroid_hz','spectral_entropy_norm','ac_energy_2000_5000_hz']
SCALES=['train_zscore','rms_scaled_raw']

def passed_dir(parent, marker, explicit=None):
    if explicit: p=explicit.resolve()
    else:
        ds=sorted(p for p in parent.glob('*') if (p/'summary.txt').is_file() and (p/'summary.txt').read_text().splitlines()[0]==marker)
        require(bool(ds),f'No {marker} under {parent}'); p=ds[-1]
    require((p/'summary.txt').read_text().splitlines()[0]==marker,f'Not {marker}: {p}')
    return p

def same_manifest(a,b):
    cols=KEY+['sha256']; pd.testing.assert_frame_equal(a[cols].sort_values(KEY).reset_index(drop=True),b[cols].sort_values(KEY).reset_index(drop=True))

def preflight(root,base,phase):
    c4=json.loads((phase/'config.json').read_text()); p3=Path(c4['phase3']); require((p3/'summary.txt').read_text().splitlines()[0]=='PHASE3_PASS','Phase 3 not passed')
    c3=json.loads((p3/'config.json').read_text()); src=Path(c3['phase1c']); cfg=json.loads((src/'config.json').read_text()); data,preds,checks,manifest=load_inputs(root,src)
    for p in [phase,p3,Path(c3['phase2'])]: same_manifest(pd.read_csv(p/'prediction_manifest.csv'),manifest)
    for n,h in c4['profile_hashes'].items(): require(sha(p3/n)==h,f'Profile changed: {n}')
    protocol=base/'run_final_ablation.py'; require(sha(protocol)==cfg['protocol_sha256'],'Training protocol changed since Phase 1C')
    hashes=pd.DataFrame(cfg['model_hashes']); exact_keys(hashes,KEY,RUNS,'models'); hashes=hashes.set_index(KEY).sha256.to_dict(); paths={}
    for m,s,l in RUNS:
        p=base/'outputs'/m/f'seed_{s}'/f'test_load_{l}'/'best_model.keras'; require(sha(p)==hashes[m,s,l],f'Model changed: {p}'); paths[m,s,l]=p
    sf=pd.read_csv(phase/'signal_features.csv'); exact_keys(sf,['test_load','sample_index'],[(l,i) for l in LOADS for i in range(len(data[l]['y']))],'signal features')
    require(np.isfinite(sf[FEATURES].to_numpy(float)).all(),'Nonfinite signal features')
    prof=pd.read_csv(p3/'sample_failure_profiles.csv'); exact_keys(prof,['method','test_load','sample_index'],[(m,l,i) for m in METHODS for l in LOADS for i in range(len(data[l]['y']))],'failure profiles')
    for l,d in data.items():
        f=sf[sf.test_load==l].sort_values('sample_index'); y=d['y']; ix=np.arange(len(y))
        for col,v in [('source_file',d['sources']),('window_start',d['starts']),('true_class',np.array(CLASSES)[y])]: require(np.array_equal(f[col],v),f'Signal metadata mismatch L{l} {col}')
        d['signals']=f.reset_index(drop=True)
        with np.load(d['path'],allow_pickle=False) as z: d['X']=z['data'].astype(np.float32)
        for m in METHODS:
            g=prof[(prof.method==m)&(prof.test_load==l)].sort_values('sample_index'); errors=sum((preds[m,s,l]!=y).astype(int) for s in SEEDS)
            for col,v in [('source_file',d['sources']),('window_start',d['starts']),('true_class',np.array(CLASSES)[y]),('error_count',errors)]+[(f'in_{t}',np.isin(ix,d['indices'][t])) for t in SUBSETS]: require(np.array_equal(g[col],v),f'Profile mismatch {m} L{l} {col}')
    split=pd.read_csv(base/'outputs'/'split_audit'/'split_assignment.csv'); cols=['load','source_file','window_start']; exact_keys(split,cols,[(l,str(f),int(w)) for l,d in data.items() for f,w in zip(d['sources'],d['starts'])],'split assignment')
    for l,d in data.items():
        z=pd.DataFrame(dict(load=l,source_file=d['sources'],window_start=d['starts'],label_id=d['y'])); g=z.merge(split,on=cols,validate='one_to_one',suffixes=('','_saved'),sort=False); require(np.array_equal(g.label_id,g.label_id_saved),'Split labels mismatch'); require(np.array_equal(g.class_name,np.array(CLASSES)[d['y']]),'Split class mismatch')
        assignment=np.full(len(z),'gap',object)
        for f in np.unique(d['sources']):
            ii=np.flatnonzero(d['sources']==f); st=d['starts'][ii]; span=st.max()-st.min(); assignment[ii[st<=st.min()+.7*span]]='train'; assignment[ii[st>=st.min()+.8*span]]='val'; require(st[assignment[ii]=='train'].max()+1024<=st[assignment[ii]=='val'].min(),'Train/val overlap')
        require(np.array_equal(g.assignment,assignment),'Split assignment changed'); d['train_idx']=np.flatnonzero(assignment=='train')
    return data,preds,checks,manifest,paths,hashes,src,prof

def extract_layers(tf,model,method):
    """Check graph connectivity, not auto-generated layer names."""
    L=tf.keras.layers
    def source(t): return tf.keras.utils.get_source_inputs(t)
    def names(t): return {a.name.split(':')[0] for a in source(t)}
    def producer(t):
        h=t._keras_history
        return h.operation if hasattr(h,'operation') else h[0]
    gap=[x for x in model.layers if isinstance(x,L.GlobalAveragePooling1D)]
    dense=[x for x in model.layers if isinstance(x,L.Dense)]
    dual=method in ('raw_fft','raw_fft_dc'); expected={'raw_input','fft_input'} if dual else {'raw_input'} if method=='raw_only' else {'fft_input'}
    require({t.name.split(':')[0] for t in model.inputs}==expected,'Input names mismatch')
    for t in model.inputs: require(tuple(t.shape[1:])==((1024,1) if t.name.split(':')[0]=='raw_input' else (513,1)),'Input shape mismatch')
    require(len(gap)==(2 if dual else 1) and len(dense)==(3 if dual else 2),'Unexpected architecture')
    require(model.count_params()==(219786 if dual else 102346),'Parameter count mismatch')
    stages={}
    for g in gap:
        ns=names(g.output); require(len(ns)==1,'GAP is not single branch'); n=next(iter(ns)); require(n in expected,'Unknown GAP source'); stages[n.replace('_input','_gap')]=g
    if dual:
        concat=model.get_layer('fusion_concat'); require(isinstance(concat,L.Concatenate),'Wrong concat type'); require([producer(t) for t in concat.input]==[stages['raw_gap'],stages['fft_gap']],'Unexpected concat order'); stages.update(concat=concat,dense256=model.get_layer('fusion_dense256'),dense128=model.get_layer('fusion_dense128'))
        require(dense[:-1]==[stages['dense256'],stages['dense128']],'Dense order mismatch')
    else: stages['dense128']=dense[0]
    require(dense[-1].units==10 and dense[-1].activation.__name__=='softmax' and producer(model.output)==dense[-1],'Wrong classifier')
    for n,g in stages.items(): require(len(g.output.shape)==2 and int(g.output.shape[-1])==(256 if n in ('concat','dense256') else 128),'Embedding dimension mismatch '+n)
    return stages

def corr(x,y):
    if len(x)<5 or np.ptp(x)==0 or np.ptp(y)==0: return np.nan
    return float(spearmanr(x,y).statistic)

def transform(train,test,scale):
    # Both variants fit exclusively on original blocked TRAIN embeddings.
    if scale=='train_zscore':
        scaler=StandardScaler().fit(train); active=scaler.var_>1e-12
        if not active.any(): return np.zeros((len(train),1)),np.zeros((len(test),1)),0
        return scaler.transform(train)[:,active],scaler.transform(test)[:,active],int(active.sum())
    # Global RMS scale preserves relative feature magnitudes, removes overall scale.
    center=train.mean(0); denom=float(np.sqrt(np.mean((train-center)**2))); denom=max(denom,1e-12)
    return (train-center)/denom,(test-center)/denom,train.shape[1]

def geometry(train,test,yt,y,idx,ident):
    dim=train.shape[1]; centers=np.stack([train[yt==c].mean(0) for c in range(10)])
    distances=np.sqrt(np.maximum(0,((test[:,None,:]-centers[None,:,:])**2).mean(2)))
    own=distances[np.arange(len(y)),y]; other=distances.copy(); other[np.arange(len(y)),y]=np.inf; rival=other.argmin(1); margin=other.min(1)-own
    nn=NearestNeighbors(n_neighbors=5,algorithm='brute',n_jobs=1).fit(train); neighbors=nn.kneighbors(test,return_distance=False); purity=(yt[neighbors]==y[:,None]).mean(1)
    closest=distances.argmin(1); rows=[]; pairrows=[]; sample=[]
    for t,ii in idx.items():
        yy=y[ii]; zz=test[ii]; sil=silhouette_samples(zz,yy,metric='euclidean') if np.any(np.ptp(zz,axis=0)>0) else np.zeros(len(ii))
        for c in [-1,*range(10)]:
            mask=np.ones(len(ii),bool) if c==-1 else yy==c; j=ii[mask]; rows.append(dict(**ident,subset=t,true_class='ALL' if c==-1 else CLASSES[c],n=len(j),silhouette=float(sil[mask].mean()),train_centroid_distance=float(own[j].mean()),rival_margin=float(margin[j].mean()),centroid_accuracy=float((closest[j]==y[j]).mean()),train_knn_purity=float(purity[j].mean()),embedding_rms=float(np.sqrt(np.mean(test[j]**2))),within_test_spread=float(np.sqrt(np.mean((test[j]-test[j].mean(0))**2)))))
        for a,b in FOCUS_PAIRS:
            j=ii[np.isin(yy,[CLASSES.index(a),CLASSES.index(b)])]; z=test[j]; lab=y[j]; ps=silhouette_samples(z,lab) if np.any(np.ptp(z,axis=0)>0) else np.zeros(len(j)); ca=z[lab==CLASSES.index(a)]; cb=z[lab==CLASSES.index(b)]; pairrows.append(dict(**ident,subset=t,class_a=a,class_b=b,n_a=len(ca),n_b=len(cb),pair_silhouette=float(ps.mean()),test_centroid_distance=float(np.sqrt(np.mean((ca.mean(0)-cb.mean(0))**2))),within_a=float(np.sqrt(np.mean((ca-ca.mean(0))**2))),within_b=float(np.sqrt(np.mean((cb-cb.mean(0))**2)))))
    return rows,pairrows,dict(own=own,margin=margin,purity=purity,rival=rival,closest=closest)

def correlations(d,metrics,pred,profile,ident):
    rows=[]; y=d['y']; f=d['signals']; vals={'centroid_distance':metrics['own'],'rival_margin':metrics['margin'],'knn_purity':metrics['purity']}; bad=(pred!=y).astype(int)
    for t,ii in d['indices'].items():
        for c in range(10):
            j=ii[y[ii]==c]; x={n:f[n].to_numpy()[j] for n in FEATURES}; x['recording_position']=d['starts'][j]; x['seed_error']=bad[j]; x['cross_seed_error_count']=profile[j]
            for k,v in vals.items():
                for n,a in x.items(): rows.append(dict(**ident,subset=t,true_class=CLASSES[c],n=len(j),geometry=k,variable=n,spearman_rho=corr(v[j],a)))
    return rows

def failure_groups(d,metrics,profile,ident):
    rows=[]; y=d['y']
    for t,ii in d['indices'].items():
        for c in range(10):
            j=ii[y[ii]==c]
            for name,mask in [('stable_correct',profile[j]==0),('persistent_4plus',profile[j]>=4),('always_wrong',profile[j]==5)]:
                q=j[mask]; n=len(q); rows.append(dict(**ident,subset=t,true_class=CLASSES[c],group=name,n=n,status='PASS' if n>=5 else 'LOW_SUPPORT',**{'median_'+k:float(np.median(metrics[v][q])) if n>=5 else np.nan for k,v in [('centroid_distance','own'),('rival_margin','margin'),('knn_purity','purity')]}))
    return rows

def pca_plot(train,test,yt,y,idx,pred,ident,path):
    import matplotlib.pyplot as plt
    if train.shape[1]<2: return False
    pca=PCA(n_components=2,svd_solver='full').fit(train); a=pca.transform(train); b=pca.transform(test)
    fig,ax=plt.subplots(figsize=(8,6)); palette=plt.get_cmap('tab10')
    for c,n in enumerate(CLASSES):
        j=idx[y[idx]==c]; ax.scatter(b[j,0],b[j,1],s=9,alpha=.65,color=palette(c),label=n); center=a[yt==c].mean(0); ax.scatter(*center,marker='X',s=70,color=palette(c),edgecolor='black')
    j=idx[pred[idx]!=y[idx]]; ax.scatter(b[j,0],b[j,1],s=22,facecolors='none',edgecolors='black',linewidth=.5,label='Wrong'); ax.set(title=f"{ident['method']} L{ident['test_load']} seed {ident['seed']} {ident['stage']}\nTrain-fitted PCA; balanced test; X=train center",xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.1%})',ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.1%})'); ax.legend(fontsize=7,ncol=2); fig.tight_layout(); fig.savefig(path,dpi=140); plt.close(fig); return True

def agg(df,keys,cols):
    x=df.groupby(keys,dropna=False)[cols].agg(['mean','std','count']).reset_index(); x.columns=['_'.join(k).rstrip('_') for k in x.columns]; return x

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path); ap.add_argument('--phase4a-dir',type=Path); ap.add_argument('--preflight-only',action='store_true'); ap.add_argument('--smoke',action='store_true'); ap.add_argument('--cpu',action='store_true'); ap.add_argument('--no-plots',action='store_true'); ap.add_argument('--threads',type=int,default=4); a=ap.parse_args(); require(a.threads>0,'threads must be positive'); threadpool_limits(limits=a.threads)
    if a.cpu: os.environ['CUDA_VISIBLE_DEVICES']='-1'
    root=(a.root or Path(__file__).resolve().parent.parent).resolve(); base=root/'final_protocol'; out=base/'feature_space_analysis'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True)
    try:
        phase=passed_dir(base/'signal_analysis','PHASE4A_PASS',a.phase4a_dir); data,preds,checks,manifest,paths,hashes,src,prof=preflight(root,base,phase); save(checks,out/'preflight_checks.csv'); save(manifest,out/'prediction_manifest.csv')
        cfg=dict(phase4a=str(phase),phase1c=str(src),signal_features_sha256=sha(phase/'signal_features.csv'),script_sha256=sha(Path(__file__)),split_sha256=sha(base/'outputs'/'split_audit'/'split_assignment.csv'),scales=SCALES,knn_k=5,focus_pairs=FOCUS_PAIRS,smoke=a.smoke,preflight_only=a.preflight_only,probability_atol=1e-4,plots_seed=42,plots_subset='balanced_nonoverlap',threads=a.threads,min_group_n=5); (out/'config.json').write_text(json.dumps(cfg,indent=2)); print('PREFLIGHT PASS: 100 model hashes, 100 predictions, 300 metrics, split and profiles verified',flush=True)
        if a.preflight_only: (out/'summary.txt').write_text('PREFLIGHT_PASS_ONLY\n'); return 0
        import tensorflow as tf
        import run_final_ablation as protocol
        for gpu in tf.config.list_physical_devices('GPU'): tf.config.experimental.set_memory_growth(gpu,True)
        tf.keras.utils.set_random_seed(42); tf.config.experimental.enable_op_determinism(); cfg['tensorflow']=tf.__version__; (out/'config.json').write_text(json.dumps(cfg,indent=2))
        runs=[('raw_only',42,0),('raw_fft_dc',42,0)] if a.smoke else RUNS
        metrics=[]; pairs=[]; correlations_rows=[]; group_rows=[]; layers=[]; reproduction=[]; plotrows=[]; sampledir=out/'sample_geometry'; sampledir.mkdir(); plotdir=out/'plots'; plotdir.mkdir()
        for run_no,(m,s,l) in enumerate(runs,1):
            k=(m,s,l); d=data[l]; y=d['y']; trainloads=[v for v in LOADS if v!=l]; X=np.concatenate([data[v]['X'][data[v]['train_idx']] for v in trainloads]); yt=np.concatenate([data[v]['y'][data[v]['train_idx']] for v in trainloads]); require(len(yt)==9660 and np.array_equal(np.unique(yt),np.arange(10)),'Unexpected training support'); require(sha(paths[k])==hashes[k],'Model hash changed')
            model=tf.keras.models.load_model(paths[k],compile=False); stages=extract_layers(tf,model,m); probe=tf.keras.Model(inputs=model.input,outputs=[g.output for g in stages.values()]+[model.output]); train_out=probe.predict(protocol.prepare_inputs(m,X),batch_size=64,verbose=0); test_out=probe.predict(protocol.prepare_inputs(m,d['X']),batch_size=64,verbose=0); pred=np.asarray(test_out[-1]); old=pd.read_csv(src/'predictions'/f'{m}_seed_{s}_load_{l}.csv').sort_values('sample_index')[[f'p_{c}' for c in CLASSES]].to_numpy(float); diff=float(np.max(np.abs(pred-old))); match=np.array_equal(pred.argmax(1),preds[k]) and np.allclose(pred,old,atol=1e-4,rtol=0); reproduction.append(dict(zip(KEY,k),max_probability_diff=diff,predicted_label_match=np.array_equal(pred.argmax(1),preds[k]),match=match)); save(pd.DataFrame(reproduction),out/'reproduction_check.csv'); require(match,f'Probe output differs from Phase 1C: {k}, max diff={diff}')
            profile=prof[(prof.method==m)&(prof.test_load==l)].sort_values('sample_index').error_count.to_numpy(); sample=pd.DataFrame(dict(sample_index=np.arange(len(y)),source_file=d['sources'],window_start=d['starts'],true_class=np.array(CLASSES)[y],predicted_class=np.array(CLASSES)[preds[k]],cross_seed_error_count=profile));
            for t,ii in d['indices'].items(): sample['in_'+t]=np.isin(np.arange(len(y)),ii)
            for (stage,g),tr,te in zip(stages.items(),train_out[:-1],test_out[:-1]):
                tr=np.asarray(tr,dtype=np.float64); te=np.asarray(te,dtype=np.float64); require(np.isfinite(tr).all() and np.isfinite(te).all() and tr.shape==(len(yt),int(g.output.shape[-1])) and te.shape==(len(y),tr.shape[1]),'Invalid embedding'); layers.append(dict(zip(KEY,k),stage=stage,layer_name=g.name,dimension=tr.shape[1],n_train=len(yt),n_test=len(y),raw_train_rms=float(np.sqrt(np.mean(tr**2))),raw_test_rms=float(np.sqrt(np.mean(te**2)))))
                for scale in SCALES:
                    ztr,zte,active=transform(tr,te,scale); ident=dict(zip(KEY,k),stage=stage,scale=scale,active_dimensions=active); rr,pp,gg=geometry(ztr,zte,yt,y,d['indices'],ident); metrics.extend(rr); pairs.extend(pp); correlations_rows.extend(correlations(d,gg,preds[k],profile,ident)); group_rows.extend(failure_groups(d,gg,profile,ident)); prefix=stage+'_'+scale; sample[prefix+'_centroid_distance']=gg['own']; sample[prefix+'_rival_margin']=gg['margin']; sample[prefix+'_knn_purity']=gg['purity']; sample[prefix+'_nearest_rival']=np.array(CLASSES)[gg['rival']]
                    if not a.no_plots and s==42 and l==0 and scale=='train_zscore':
                        p=plotdir/f'{m}_{stage}_L{l}_seed{s}_pca.png'; made=pca_plot(ztr,zte,yt,y,d['indices']['balanced_nonoverlap'],preds[k],ident,p); plotrows.append(dict(**ident,file=str(p) if made else '',status='PASS' if made else 'LOW_DIMENSION'))
            save(sample,sampledir/f'{m}_seed_{s}_load_{l}.csv'); print(f'[{run_no}/{len(runs)}] {m} seed={s} L{l}: {len(stages)} layers, probability max diff={diff:.3g}',flush=True); del model,probe,train_out,test_out,X; tf.keras.backend.clear_session(); gc.collect()
        df=pd.DataFrame(metrics); pf=pd.DataFrame(pairs); cf=pd.DataFrame(correlations_rows); lf=pd.DataFrame(layers); expected_layers=sum(5 if m in ('raw_fft','raw_fft_dc') else 2 for m,s,l in runs); require(len(lf)==expected_layers and len(df)==expected_layers*2*3*11 and len(pf)==expected_layers*2*3*3,'Output cardinality mismatch')
        gf=pd.DataFrame(group_rows); save(gf,out/'failure_group_geometry_per_seed.csv'); save(agg(gf,['method','test_load','stage','scale','subset','true_class','group'],['median_centroid_distance','median_rival_margin','median_knn_purity']),out/'failure_group_geometry_aggregate.csv'); save(lf,out/'layer_inventory.csv'); save(df,out/'geometry_per_seed.csv'); save(pf,out/'pair_geometry_per_seed.csv'); save(cf,out/'signal_geometry_correlations_per_seed.csv'); save(pd.DataFrame(plotrows,columns=list(plotrows[0]) if plotrows else ['method','seed','test_load','stage','scale','active_dimensions','file','status']),out/'plot_manifest.csv')
        keys=['method','test_load','stage','scale','subset','true_class']; vals=['silhouette','train_centroid_distance','rival_margin','centroid_accuracy','train_knn_purity','embedding_rms','within_test_spread']; save(agg(df,keys,vals),out/'geometry_aggregate.csv'); save(agg(pf,['method','test_load','stage','scale','subset','class_a','class_b'],['pair_silhouette','test_centroid_distance','within_a','within_b']),out/'pair_geometry_aggregate.csv'); save(agg(cf,keys+['geometry','variable'],['spearman_rho']),out/'signal_geometry_correlations_aggregate.csv')
        # Paired within-model differences. Comparisons are descriptive, never causal.
        deltas=[]
        for (m,l,s,scale,t,c),g in df.groupby(['method','test_load','seed','scale','subset','true_class']):
            z=g.set_index('stage'); comparisons=[('raw_gap','concat'),('fft_gap','concat'),('concat','dense256'),('dense256','dense128'),('fft_gap','dense128')] if m in ('raw_fft','raw_fft_dc') else [(('raw_gap' if m=='raw_only' else 'fft_gap'),'dense128')]
            for b,e in comparisons: deltas.append(dict(method=m,test_load=l,seed=s,scale=scale,subset=t,true_class=c,before=b,after=e,**{v:float(z.loc[e,v]-z.loc[b,v]) for v in ['silhouette','rival_margin','train_knn_purity','centroid_accuracy']}))
        dd=pd.DataFrame(deltas); save(dd,out/'stage_deltas_per_seed.csv'); save(agg(dd,['method','test_load','scale','subset','true_class','before','after'],['silhouette','rival_margin','train_knn_purity','centroid_accuracy']),out/'stage_deltas_aggregate.csv')
        marker='SMOKE_PASS_ONLY' if a.smoke else 'PHASE4B_PASS'; text=f'{marker}\n{len(runs)} models; {len(lf)} layer instances; {len(df)} geometry rows.\nTrain-only fitted scaling, centroids, neighbors and PCA. No training or weight changes. Test silhouettes descriptive; correlated windows and nested subsets; seed repetitions not independent. Geometry is metric/dimension dependent; layer comparisons do not establish causality. Phase 4A signal features checked for identity and finiteness, not independently recomputed.\n'; (out/'summary.txt').write_text(text); print(text,out,flush=True); return 0
    except Exception:
        (out/'summary.txt').write_text('PHASE4B_FAILED\n'+traceback.format_exc()); traceback.print_exc(); return 2
if __name__=='__main__': sys.exit(main())
