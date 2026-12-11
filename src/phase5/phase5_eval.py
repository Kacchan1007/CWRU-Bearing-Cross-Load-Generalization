"""Separate frozen evaluation, fixed C control and CPU final acceptance."""
import argparse
import time
import traceback

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,precision_recall_fscore_support

import common as c
from models import LABELS,SPECS,audit,inputs_for
from train import gpu_environment,validate_train,verified_attempt

METHODS=('raw_only','fft_only_dc')
KEYS=('sample_index','source_file','window_start','true_id')


def check_prob(p,n):
    c.need(p.shape==(n,10) and p.dtype==np.float32 and np.isfinite(p).all()
           and (p>=0).all() and (p<=1).all() and np.max(np.abs(p.sum(1)-1))<1e-5,'Probability contract differs')


def outer_data(lock,l):
    with np.load(c.source(lock,c.dataset(l)),allow_pickle=False) as z:
        keys=dict(sample_index=np.arange(len(z['label_ids'])),source_file=z['source_file'],window_start=z['window_start'],
                  true_id=z['label_ids'])
        x=z['data']
        c.need(z['class_names'].tolist()==list(LABELS) and set(z['load_hp'])=={l} and len(x)==4600,'Outer identity differs')
    subsets={'original':keys['sample_index']}
    for t in c.SUBSETS[1:]:
        rows=[r for r in c.rows(c.source(lock,f'{c.PHASE1}/{t}_indices.csv')) if int(r['load'])==l]
        ix=np.array(sorted(int(r['sample_index']) for r in rows))
        c.need(len(ix)==len(set(ix)) and np.all((0<=ix)&(ix<4600)),'Outer subset duplicate or out of range')
        for r in rows:
            i=int(r['sample_index'])
            c.need(r['source_file']==keys['source_file'][i] and int(r['window_start'])==keys['window_start'][i]
                   and r['class_name']==LABELS[keys['true_id'][i]],'Outer subset sample key differs')
        subsets[t]=ix
    c.need(len(subsets['balanced_nonoverlap'])==620 and np.isin(subsets['balanced_nonoverlap'],subsets['nonoverlap']).all()
           and np.array_equal(np.bincount(keys['true_id'][subsets['balanced_nonoverlap']],minlength=10),np.full(10,62)),
           'Wrong Balanced Nonoverlap membership')
    return x,keys,subsets


def old_predictions(lock,outer,seed,method,keys,subsets):
    rel=f'{c.PHASE1}/predictions/{method}_seed_{seed}_load_{outer}.csv'
    rows=c.rows(c.source(lock,rel))
    c.need(len(rows)==4600,'Wrong legacy prediction size')
    for i,r in enumerate(rows):
        c.need(all(str(keys[k][i])==r[k] for k in KEYS) and int(r['seed'])==seed
               and int(r['test_load'])==outer and r['method']==method,'Wrong legacy prediction keys')
    for t,ix in subsets.items():
        c.need(np.array_equal([i for i,r in enumerate(rows) if r[f'in_{t}']=='True'],ix),'Historical prediction subset differs')
    p=np.array([[float(r[f'p_{name}']) for name in LABELS] for r in rows],dtype=np.float32)
    check_prob(p,4600)
    c.need(np.array_equal(p.argmax(1),[int(r['predicted_id']) for r in rows]),'Legacy class/probability mismatch')
    return p


def save_probs(path,keys,subsets,p):
    check_prob(p,4600)
    with path.open('xb') as f:
        np.savez_compressed(f,**keys,**{f'indices_{k}':v for k,v in subsets.items()},
                            class_names=np.array(LABELS),probabilities=p,predicted_id=p.argmax(1))


def score_rows(identity,keys,subsets,p):
    y=keys['true_id']
    pred=p.argmax(1)
    results=[]
    classes=[]
    cm=[]
    recordings=[]
    for subset,ix in subsets.items():
        a,b=y[ix],pred[ix]
        tag=dict(**identity,subset=subset)
        scores=dict(n=len(ix),accuracy=float((a==b).mean()),
                    macro_f1=float(f1_score(a,b,labels=range(10),average='macro',zero_division=0)))
        results.append(dict(**tag,**scores))
        pr,re,f,s=precision_recall_fscore_support(a,b,labels=range(10),zero_division=0)
        confusion=np.bincount(10*a+b,minlength=100).reshape(10,10)
        for k,name in enumerate(LABELS):
            classes.append(dict(**tag,class_id=k,class_name=name,precision=float(pr[k]),recall=float(re[k]),f1=float(f[k]),support=int(s[k])))
            cm.extend(dict(**tag,true_id=k,predicted_id=j,count=int(confusion[k,j])) for j in range(10))
        for src in np.unique(keys['source_file'][ix]):
            mask=keys['source_file'][ix]==src
            recordings.append(dict(**tag,source_file=str(src),class_id=int(a[mask][0]),n=int(mask.sum()),
                                   correct=int((a[mask]==b[mask]).sum()),accuracy=float((a[mask]==b[mask]).mean())))
    return results,classes,cm,recordings


def transition(y,left,right):
    a,b=left==y,right==y
    cc,cw,wc,ww=(int(x.sum()) for x in (a&b,a&~b,~a&b,~a&~b))
    delta=float(b.mean()-a.mean())
    c.need(cc+cw+wc+ww==len(y) and abs(delta-(wc-cw)/len(y))<1e-12,'Paired transition identity failed')
    return dict(n=len(y),CC=cc,CW=cw,WC=wc,WW=ww,net=wc-cw,accuracy_delta=delta,
                macro_f1_delta=float(f1_score(y,right,labels=range(10),average='macro',zero_division=0)-
                                     f1_score(y,left,labels=range(10),average='macro',zero_division=0)))


def append(dst,src):
    for a,b in zip(dst,src,strict=True):
        a.extend(b)


def evaluate(lock,pin,root,out,training,tasks):
    tf,env,libraries,weights=gpu_environment()
    protocol=c.protocol(lock)
    c.check_protocol(protocol)
    splits={l:outer_data(lock,l) for l in c.LOADS}
    metrics=([],[],[],[])
    all_preds={}
    ledger=[]
    for task in tasks:
        p,r=verified_attempt(root,task,pin,'formal')
        source=c.pinned(p,'best.keras',r['artifacts']['best.keras'])
        model_name=task['model']; outer=int(task['outer']); seed=int(task['seed'])
        x,k,ix=splits[outer]
        tf.keras.backend.clear_session()
        protocol.set_seed(seed)
        model=tf.keras.models.load_model(source,compile=False,safe_mode=True)
        audit(tf.keras,model,model_name)
        before=weights(model)
        c.need(before==r['weights_sha256'],'Frozen model differs from sealed fit')
        p=model.predict(inputs_for(protocol,model_name,x),batch_size=64,verbose=0)
        c.need(before==weights(model) and c.sha(source)==r['artifacts']['best.keras'],'Checkpoint/weights changed during prediction')
        path=out/(task['task']+'.npz')
        save_probs(path,k,ix,p)
        all_preds[outer,seed,model_name]=p.argmax(1)
        tag=dict(outer=outer,seed=seed,model=model_name)
        append(metrics,score_rows(tag,k,ix,p))
        ledger.append(dict(**tag,checkpoint_sha256=r['artifacts']['best.keras'],weights_sha256=before,epochs=r['epochs'],
                           parameters=int(task['parameters']),training_seconds=r['training_seconds'],predictions_sha256=c.sha(path)))
    pairs=[]
    controls=(('A_RR','A_FF'),('A_RR','A_RF'),('A_FF','A_RF'),('H_FFTDC','B102_FF'),('B220_F','A_FF'))
    for l,(_,k,ix) in splits.items():
        for s in c.SEEDS:
            all_preds[l,s,'H_FFTDC']=old_predictions(lock,l,s,'fft_only_dc',k,ix).argmax(1)
            for a,b in controls:
                for t,i in ix.items():
                    pairs.append(dict(outer=l,seed=s,subset=t,left=a,right=b,**transition(k['true_id'][i],
                                     all_preds[l,s,a][i],all_preds[l,s,b][i])))
    for name,table in zip(('metrics','classwise','confusion','recording'),metrics,strict=True):
        c.csvwrite(out/(name+'.csv'),table)
    c.csvwrite(out/'pairs.csv',pairs)
    c.csvwrite(out/'checkpoints.csv',ledger)
    c.write(out/'runtime.json',dict(**env,**libraries()))


def control(lock,out):
    pairings=c.rows(c.HOME/'locked/phase5_prediction_pairing.csv')
    metrics=([],[],[],[])
    differences=[]
    complementary=[]
    for l in c.LOADS:
        _,keys,subsets=outer_data(lock,l)
        probs={(s,m):old_predictions(lock,l,s,m,keys,subsets) for s in c.SEEDS for m in METHODS}
        for s in c.SEEDS:
            for m in METHODS:
                a=probs[s,m]
                items=[r for r in pairings if (int(r['outer']),int(r['anchor_seed']),r['anchor_method'])==(l,s,m)]
                c.need(len(items)==2 and {r['partner_method'] for r in items}==set(METHODS),'C pairing coverage differs')
                pred={}
                for r in items:
                    partner=int(r['partner_seed'])
                    c.need(partner==c.SEEDS[(c.SEEDS.index(s)+1)%5] and r['anchor_weight']==r['partner_weight']=='0.5',
                           'Unexpected C partner or weight')
                    b=probs[partner,r['partner_method']]
                    p=.5*a+.5*b
                    arm='same' if m==r['partner_method'] else 'mixed'
                    pred[arm]=p.argmax(1)
                    tag=dict(outer=l,seed=s,anchor=m,partner_seed=partner,partner_method=r['partner_method'],arm=arm)
                    save_probs(out/f'load{l}_s{s}_{m}_{arm}.npz',keys,subsets,p)
                    append(metrics,score_rows(tag,keys,subsets,p))
                    for t,i in subsets.items():
                        truth=keys['true_id'][i]
                        aa,bb,cc=a.argmax(1)[i]==truth,b.argmax(1)[i]==truth,pred[arm][i]==truth
                        complementary.append(dict(**tag,subset=t,n=len(i),both_correct=int((aa&bb).sum()),
                            anchor_only=int((aa&~bb).sum()),partner_only=int((~aa&bb).sum()),neither=int((~aa&~bb).sum()),
                            new_errors_on_both_correct=int((aa&bb&~cc).sum()),corrected_when_both_wrong=int((~aa&~bb&cc).sum()),
                            fusion_correct_on_complementary=int(((aa^bb)&cc).sum())))
                for t,i in subsets.items():
                    differences.append(dict(outer=l,seed=s,anchor=m,subset=t,left='same',right='mixed',
                        **transition(keys['true_id'][i],pred['same'][i],pred['mixed'][i])))
    c.need(len(pairings)==80,'C pairing size differs')
    for name,table in zip(('metrics','classwise','confusion','recording'),metrics,strict=True):
        c.csvwrite(out/(name+'.csv'),table)
    c.csvwrite(out/'pairs.csv',differences)
    c.csvwrite(out/'complementarity.csv',complementary)


def verified_receipt(folder,digest,stage,pin,train_hash):
    r=c.read(c.pinned(folder,'RECEIPT.json',digest))
    c.need(r['stage']==stage and r['pin']==pin and r['training_sha256']==train_hash,'Results receipt identity differs')
    for rel,h in r['artifacts'].items():
        c.pinned(folder,rel,h)
    return r


def compare_table(path,generated):
    old=pd.read_csv(path,float_precision='round_trip')
    new=pd.DataFrame(generated)
    c.need(list(old.columns)==list(new.columns) and len(old)==len(new),f'{path.name} shape differs')
    identity=[k for k in ('outer','seed','model','anchor','arm','subset','class_id','true_id','predicted_id',
                          'source_file','left','right','partner_seed','partner_method') if k in new]
    a,b=(x.sort_values(identity).reset_index(drop=True) for x in (old,new))
    for k in a:
        if b[k].dtype.kind=='f':
            c.need(np.allclose(a[k],b[k],rtol=0,atol=1e-12),f'{path.name} {k} differs')
        else:
            c.need(np.array_equal(a[k],b[k]),f'{path.name} {k} differs')


def aggregate(lock,root,out,pin,train_hash,evaluation,c_control):
    datasets={l:outer_data(lock,l)[1:] for l in c.LOADS}
    for stage,commitment,expect in [('evaluate',evaluation,100),('control',c_control,80)]:
        path=root/stage
        r=verified_receipt(path,commitment,stage,pin,train_hash)
        files=[n for n in r['artifacts'] if n.endswith('.npz')]
        c.need(len(files)==expect,'Prediction count differs')
        scores=pd.read_csv(path/'metrics.csv',float_precision='round_trip')
        c.need(len(scores)==expect*3,'Metrics count differs')
        scores['verified']=False
        rebuilt=([],[],[],[])
        predicted={}
        fixed=c.rows(c.HOME/'locked/phase5_prediction_pairing.csv') if stage=='control' else []
        old={}
        for n in files:
            with np.load(path/n,allow_pickle=False) as z:
                key={k:z[k] for k in KEYS}
                p=z['probabilities']
                check_prob(p,4600)
                c.need(np.array_equal(z['predicted_id'],p.argmax(1)),'Saved argmax differs')
                ix={t:z['indices_'+t] for t in c.SUBSETS}
                if stage=='evaluate':
                    m,s,l=n[:-4].split('__')
                    l,s=int(l[1:]),int(s[1:])
                    mask=(scores.model==m)&(scores.seed==s)&(scores.outer==l)
                    tag=dict(outer=l,seed=s,model=m)
                    predicted[l,s,m]=p.argmax(1)
                else:
                    l,s,remainder=n[:-4].split('_',2)
                    m,arm=remainder.rsplit('_',1)
                    l,s=int(l[4:]),int(s[1:])
                    mask=(scores.anchor==m)&(scores.arm==arm)&(scores.seed==s)&(scores.outer==l)
                    pairing,=[v for v in fixed if int(v['outer'])==l and int(v['anchor_seed'])==s
                              and v['anchor_method']==m and ('same' if m==v['partner_method'] else 'mixed')==arm]
                    partner,pm=int(pairing['partner_seed']),pairing['partner_method']
                    tag=dict(outer=l,seed=s,anchor=m,partner_seed=partner,partner_method=pm,arm=arm)
                    for seed,method in ((s,m),(partner,pm)):
                        if (l,seed,method) not in old:
                            old[l,seed,method]=old_predictions(lock,l,seed,method,*datasets[l])
                    c.need(np.array_equal(p,.5*old[l,s,m]+.5*old[l,partner,pm]),'Fixed C probability differs')
                    predicted[l,s,m,arm]=p.argmax(1)
                truth,subsets=datasets[l]
                c.need(z['class_names'].tolist()==list(LABELS)
                       and all(np.array_equal(key[k],truth[k]) for k in KEYS)
                       and all(np.array_equal(ix[k],subsets[k]) for k in c.SUBSETS),'Accepted NPZ sample identity differs')
                append(rebuilt,score_rows(tag,key,ix,p))
                for t,i in ix.items():
                    j=mask&(scores.subset==t)
                    y,b=key['true_id'][i],p.argmax(1)[i]
                    c.need(int(j.sum())==1 and not scores.loc[j,'verified'].iloc[0]
                           and scores.loc[j,'n'].iloc[0]==len(i)
                           and abs(scores.loc[j,'accuracy'].iloc[0]-float((y==b).mean()))<1e-12
                           and abs(scores.loc[j,'macro_f1'].iloc[0]-f1_score(y,b,labels=range(10),average='macro',zero_division=0))<1e-12,
                           'Saved metrics differ from recomputation')
                    scores.loc[j,'verified']=True
        c.need(scores.verified.all(),'Incomplete recomputation')
        for name,rows in zip(('metrics','classwise','confusion','recording'),rebuilt,strict=True):
            compare_table(path/(name+'.csv'),rows)
        grouping=['model','subset'] if stage=='evaluate' else ['anchor','arm','subset']
        values=['accuracy','macro_f1']
        by=scores.groupby(['outer',*grouping],as_index=False)[values].mean()
        by.to_csv(out/f'{stage}_per_load.csv',index=False,mode='x')
        by.groupby(grouping,as_index=False)[values].mean().to_csv(out/f'{stage}_equal_load.csv',index=False,mode='x')
        pairs=pd.read_csv(path/'pairs.csv',float_precision='round_trip')
        verified_pairs=[]
        for r in pairs.to_dict('records'):
            l,s,t=r['outer'],r['seed'],r['subset']
            truth,ix=datasets[l]
            i=ix[t]
            tag={k:r[k] for k in ('outer','seed','subset','left','right')}
            if stage=='control':
                m=r['anchor']
                tag=dict(outer=l,seed=s,anchor=m,subset=t,left=r['left'],right=r['right'])
                left,right=(predicted[l,s,m,r[side]] for side in ('left','right'))
            else:
                base=(l,s,'H_FFTDC')
                if base not in predicted:
                    predicted[base]=old_predictions(lock,l,s,'fft_only_dc',truth,ix).argmax(1)
                left,right=(predicted[l,s,r[side]] for side in ('left','right'))
            verified_pairs.append(dict(**tag,**transition(truth['true_id'][i],left[i],right[i])))
        c.need(len(pairs)==(300 if stage=='evaluate' else 120)
               and not pairs.duplicated(subset=[k for k in ('outer','seed','subset','left','right','anchor') if k in pairs]).any(),
               'Wrong pair coverage')
        compare_table(path/'pairs.csv',verified_pairs)
        c.need(np.all(pairs.CC+pairs.CW+pairs.WC+pairs.WW==pairs.n)
               and np.max(np.abs(pairs.accuracy_delta-(pairs.WC-pairs.CW)/pairs.n))<1e-12,'Paired ledger invalid')
        gp=['left','right','subset'] if stage=='evaluate' else ['anchor','left','right','subset']
        pairs.groupby(gp,as_index=False).agg(macro_f1_delta=('macro_f1_delta','mean'),accuracy_delta=('accuracy_delta','mean'),
            CC=('CC','sum'),CW=('CW','sum'),WC=('WC','sum'),WW=('WW','sum'),net=('net','sum')).to_csv(
                out/f'{stage}_paired_summary.csv',index=False,mode='x')
    c.write(out/'ACCEPTANCE.json',dict(status='EXPLORATORY_RESULTS_VERIFIED',formal_predictions=100,control_predictions=80,
                 recomputed_metric_rows=540,evaluate_sha256=evaluation,control_sha256=c_control))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('evaluate','control','aggregate'))
    p.add_argument('--pin',required=True)
    p.add_argument('--approve',required=True)
    p.add_argument('--train-sha',required=True)
    p.add_argument('--evaluate-sha')
    p.add_argument('--control-sha')
    args=p.parse_args()
    c.need(args.approve==f'PHASE5_{args.stage.upper()}_AUTHORIZED','Independent stage approval required')
    locked=c.lock(args.pin)
    root=c.guard_root(c.RUN)
    tasks=c.rows(c.HOME/'locked/tasks.csv')
    train=validate_train(args.pin,args.train_sha,tasks)
    out=root/args.stage
    c.need(out.resolve()==out,'Unsafe stage path')
    out.mkdir(exist_ok=False)
    c.write(out/'source_before.json',c.validate_sources())
    try:
        if args.stage=='evaluate':
            evaluate(locked,args.pin,root,out,train,tasks)
        elif args.stage=='control':
            control(locked,out)
        else:
            c.need(args.evaluate_sha and args.control_sha,'Reviewed evaluation and control seals are required')
            aggregate(locked,root,out,args.pin,args.train_sha,args.evaluate_sha,args.control_sha)
    except BaseException:
        (out/'FAIL.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise
    finally:
        c.write(out/'source_after.json',c.validate_sources())
    c.write(out/'RECEIPT.json',dict(stage=args.stage,pin=args.pin,training_sha256=args.train_sha,
                                   artifacts={p.name:c.sha(p) for p in sorted(out.iterdir()) if p.is_file()}))
    print(args.stage,c.sha(out/'RECEIPT.json'),flush=True)


if __name__=='__main__':
    main()

