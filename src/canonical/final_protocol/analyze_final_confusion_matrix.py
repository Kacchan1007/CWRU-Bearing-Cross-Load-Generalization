"""Inference-only audit of final CWRU models; run from final_protocol/."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score
import tensorflow as tf
import run_final_ablation as protocol

METHODS = ['fft_only', 'fft_only_dc', 'raw_fft_dc']
SEEDS = [1, 7, 21, 42, 123]
LOAD = 0


def main():
    root = protocol.find_project_root()
    base = root / 'final_protocol' / 'outputs'
    out = root / 'final_protocol' / 'confusion_analysis_load0'
    out.mkdir(parents=True, exist_ok=True)
    names = protocol.CLASS_NAMES
    k = len(names)
    ds = protocol.load_npz(root / 'processed' / f'CWRU_48k_load_{LOAD}_CNN_data.npz')
    y = ds['y']
    if y.ndim != 1 or set(y.tolist()) != set(range(k)):
        raise ValueError('Unexpected labels in test data')
    expected = pd.read_csv(base / 'final_ablation_all_runs.csv')
    paths = {(m,s): base/m/f'seed_{s}'/f'test_load_{LOAD}'/'best_model.keras' for m in METHODS for s in SEEDS}
    for p in paths.values():
        if not p.is_file(): raise FileNotFoundError(p)
    for gpu in tf.config.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(gpu, True)
    rows, checks, predictions = [], [], []
    matrices = {}
    for method in METHODS:
        inputs = protocol.prepare_inputs(method, ds['X'])
        normalized = []
        for seed in SEEDS:
            tf.keras.backend.clear_session()
            model = tf.keras.models.load_model(paths[method,seed], compile=False)
            probs = np.asarray(model.predict(inputs, batch_size=64, verbose=0))
            if probs.shape != (len(y),k) or not np.isfinite(probs).all() or not np.allclose(probs.sum(axis=1),1,atol=1e-4):
                raise ValueError('Unexpected model probabilities')
            pred = probs.argmax(axis=1)
            acc, f1 = accuracy_score(y,pred), f1_score(y,pred,average='macro')
            ref = expected[(expected.method==method)&(expected.seed==seed)&(expected.test_load==LOAD)]
            if len(ref)!=1: raise ValueError(f'Missing or duplicate reference: {method} {seed}')
            a0,f0 = float(ref.iloc[0].accuracy),float(ref.iloc[0].macro_f1)
            checks.append(dict(method=method,seed=seed,accuracy=acc,reference_accuracy=a0,macro_f1=f1,reference_macro_f1=f0,match=abs(acc-a0)<1e-6 and abs(f1-f0)<1e-6))
            cm = confusion_matrix(y,pred,labels=np.arange(k))
            rates = cm / cm.sum(axis=1,keepdims=True)
            normalized.append(rates)
            for i in range(k):
                for j in range(k):
                    rows.append(dict(method=method,seed=seed,true_class=names[i],predicted_class=names[j],count=cm[i,j],rate=rates[i,j]))
            for idx in range(len(y)):
                predictions.append(dict(method=method,seed=seed,sample_index=idx,source_file=ds['source_file'][idx],window_start=ds['window_start'][idx],true_class=names[y[idx]],predicted_class=names[pred[idx]],true_probability=probs[idx,y[idx]],predicted_probability=probs[idx,pred[idx]],**{f'p_{name}':probs[idx,j] for j,name in enumerate(names)}))
            print(f'{method} seed={seed}: Acc={acc:.4f} F1={f1:.4f} reference_match={checks[-1]["match"]}',flush=True)
            del model
        matrices[method] = np.stack(normalized)
    check = pd.DataFrame(checks)
    check.to_csv(out/'reproduction_check.csv',index=False)
    if not check['match'].all():
        raise RuntimeError('Reference metrics mismatch; inspect reproduction_check.csv before interpreting results.')
    df = pd.DataFrame(rows)
    df.to_csv(out/'confusion_per_seed.csv',index=False)
    pd.DataFrame(predictions).to_csv(out/'sample_predictions.csv',index=False)
    agg = df.groupby(['method','true_class','predicted_class'],sort=False).agg(rate_mean=('rate','mean'),rate_std=('rate','std'),count_mean=('count','mean')).reset_index()
    agg.to_csv(out/'confusion_aggregate.csv',index=False)
    errors = agg[agg.true_class!=agg.predicted_class].sort_values(['method','rate_mean'],ascending=[True,False])
    errors.to_csv(out/'error_ranking.csv',index=False)
    def plot(matrix, title, path, delta=False):
        fig,ax=plt.subplots(figsize=(11,9))
        lim=max(np.abs(matrix).max(),1) if delta else 100
        im=ax.imshow(matrix,cmap='RdBu_r' if delta else 'Blues',vmin=-lim if delta else 0,vmax=lim)
        ax.set_xticks(range(k),names,rotation=45,ha='right'); ax.set_yticks(range(k),names)
        ax.set(xlabel='Predicted class',ylabel='True class',title=title)
        for i in range(k):
            for j in range(k):
                ax.text(j,i,f'{matrix[i,j]:+.1f}' if delta else f'{matrix[i,j]:.1f}',ha='center',va='center',fontsize=8,color='white' if abs(matrix[i,j])>lim*.6 else 'black')
        fig.colorbar(im,ax=ax,label='Percentage points' if delta else 'Percent')
        fig.tight_layout(); fig.savefig(path,dpi=160); plt.close(fig)
    for m, arr in matrices.items():
        mean=arr.mean(axis=0)*100
        plot(mean,f'{m} | Load 0 | 5-seed mean (%)',out/f'{m}_mean_confusion.png')
        pd.DataFrame(mean,index=names,columns=names).to_csv(out/f'{m}_mean_confusion_percent.csv')
        print('\n',m,'top error directions:')
        print(errors[errors.method==m].head(8).to_string(index=False))
    shifts=[]
    for before,after in [('fft_only','fft_only_dc'),('fft_only_dc','raw_fft_dc')]:
        delta=(matrices[after]-matrices[before])*100
        plot(delta.mean(axis=0),f'{after} minus {before} (pp)',out/f'{after}_minus_{before}.png',True)
        for i in range(k):
            for j in range(k):
                shifts.append(dict(before=before,after=after,true_class=names[i],predicted_class=names[j],delta_mean_pp=delta[:,i,j].mean(),delta_std_pp=delta[:,i,j].std(ddof=1)))
    pd.DataFrame(shifts).to_csv(out/'paired_error_shifts.csv',index=False)
    print('\nDONE:',out)

if __name__=='__main__': main()
