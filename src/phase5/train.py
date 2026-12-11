"""Phase5 engineering pilot and frozen formal training lifecycle."""
import argparse
import importlib.util
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np

import common as c
from models import SPECS,audit,build,inputs_for


def train_data(protocol,lock,task,loader=None):
    outer=int(task['outer'])
    loads=tuple(int(x) for x in task['train_loads'].split('+'))
    c.need(outer in c.LOADS and loads==tuple(l for l in c.LOADS if l!=outer),'Outer load isolation violated')
    loader=loader or (lambda l:protocol.load_npz(c.source(lock,c.dataset(l))))
    datasets={l:loader(l) for l in loads}
    audits,assign=[],[]
    data=protocol.build_split_for_training_loads(datasets,list(loads),audits,assign)
    protocol.verify_global_split(data)
    c.need(set(np.unique(data['load_id']))==set(loads),'Unexpected training load')
    def key(r):
        return (int(r['load']),r['source_file'],int(r['window_start']),int(r['label_id']),r['class_name'],r['assignment'])
    reference=[key(r) for r in c.rows(c.source(lock,c.SPLIT)) if int(r['load']) in loads]
    c.need(len(assign)==len(reference)==13800 and sorted(key(r) for r in assign)==sorted(reference),
           'Training split differs from sealed split')
    tr,va=data['train_idx'],data['val_idx']
    c.need(not np.intersect1d(tr,va).size and np.all(data['assignment'][tr]=='train')
           and np.all(data['assignment'][va]=='val'),'Unexpected train/validation membership')
    return data,audits,assign


def gpu_environment():
    p=c.OUT/'CWRU_phase4c2c_formal_v2/infer.py'
    sys.path.insert(0,str(p.parent))
    try:
        spec=importlib.util.spec_from_file_location('phase5_gpu_reference',p)
        m=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        tf,env=m.runtime()
        return tf,env,m.loaded_libraries,m.weight_sha
    finally:
        sys.path.remove(str(p.parent))


def immutable_task(task):
    return task['task']


def attempts(root,task):
    parent=root/'fits'/immutable_task(task)
    c.need(parent.resolve()==parent,'Unsafe attempt path')
    if not parent.exists():
        return []
    children=sorted(parent.iterdir())
    c.need(all(p.is_dir() and p.resolve()==p and re.fullmatch(r'attempt_[0-9]{4}',p.name) for p in children),
           'Unexpected attempt entry')
    return children


def verified_attempt(root,task,pin,mode):
    files=attempts(root,task)
    for p in files:
        r=p/'COMPLETE.json'
        if not r.exists():
            continue
        rec=c.read(r)
        c.need(rec['task']==task and rec['pin']==pin and rec['mode']==mode and rec['completed'] is True,
               'Completion receipt identity differs')
        c.need(set(rec['artifacts'])=={'best.keras','history.csv','config.json','split.csv','split_audit.csv','runtime.json'},
               'Incomplete artifact receipt')
        for rel,h in rec['artifacts'].items():
            c.pinned(p,rel,h)
        return p,rec
    return None


def begin_attempt(root,task,retry=False):
    old=attempts(root,task)
    c.need(not old or retry,'Incomplete prior attempt retained. Use --retry with this exact task ID.')
    n=max((int(p.name[-4:]) for p in old),default=0)+1
    p=root/'fits'/task['task']/f'attempt_{n:04d}'
    p.mkdir(parents=True,exist_ok=False)
    return p


def fit_one(tf,protocol,env,devices,weight_hash,lock,pin,root,task,mode,retry=False):
    out=begin_attempt(root,task,retry)
    start=time.monotonic()
    try:
        tf.keras.backend.clear_session()
        protocol.set_seed(int(task['seed']))
        data,audits,assign=train_data(protocol,lock,task)
        tr,va=data['train_idx'],data['val_idx']
        method=task['model']
        x=inputs_for(protocol,method,data['X'])
        if isinstance(x,list):
            xtr=[v[tr] for v in x]
            xva=[v[va] for v in x]
        else:
            xtr=protocol.slice_inputs(x,tr)
            xva=protocol.slice_inputs(x,va)
        model=protocol.compile_model(build(tf.keras,method))
        audited=audit(tf.keras,model,method)
        c.need(audited['trainable']==int(task['parameters']),'Task parameter count differs')
        epochs=2 if mode=='pilot' else 50
        c.write(out/'config.json',dict(task=task,pin=pin,mode=mode,epochs_cap=epochs,train_windows=len(tr),
                 val_windows=len(va),architecture=audited,initial_weights_sha256=weight_hash(model)))
        c.csvwrite(out/'split.csv',assign)
        c.csvwrite(out/'split_audit.csv',audits)
        tf.config.experimental.reset_memory_stats('GPU:0')
        class EpochTiming(tf.keras.callbacks.Callback):
            times=[]
            def on_epoch_begin(self, epoch, logs=None):
                self.began=time.monotonic()
            def on_epoch_end(self, epoch, logs=None):
                c.need(logs and np.isfinite(logs['loss']) and np.isfinite(logs['val_loss']),'Nonfinite epoch loss')
                self.times.append(time.monotonic()-self.began)
        timing=EpochTiming()
        model_path=out/'best.keras'
        callbacks=protocol.make_callbacks(model_path)
        t=time.monotonic()
        history=model.fit(xtr,data['y'][tr],validation_data=(xva,data['y'][va]),batch_size=64,
                          epochs=epochs,shuffle=True,callbacks=[*callbacks,timing],verbose=0).history
        training_seconds=time.monotonic()-t
        n=len(timing.times)
        c.need(n>0 and n<=epochs and all(len(v)==n and np.isfinite(v).all() for v in history.values()),'History invalid')
        c.need(mode!='pilot' or n==epochs,'Engineering pilot requires exactly two epochs')
        loaded=tf.keras.models.load_model(model_path,compile=False,safe_mode=True)
        audit(tf.keras,loaded,method)
        probe=[v[:4] for v in xva] if isinstance(xva,list) else xva[:4]
        probs=loaded(probe,training=False).numpy()
        c.need(probs.shape==(4,10) and probs.dtype==np.float32 and np.isfinite(probs).all()
               and (probs>=0).all() and (probs<=1).all() and np.max(abs(probs.sum(1)-1))<1e-5,
               'Validation-only checkpoint reload probe invalid')
        c.csvwrite(out/'history.csv',[dict(epoch=i+1,seconds=timing.times[i],**{k:float(v[i]) for k,v in history.items()}) for i in range(n)])
        c.write(out/'runtime.json',dict(**env,**devices(),peak_gpu_bytes=tf.config.experimental.get_memory_info('GPU:0')['peak']))
        artifact={f.name:c.sha(f) for f in out.iterdir() if f.is_file()}
        c.write(out/'COMPLETE.json',dict(task=task,pin=pin,mode=mode,completed=True,artifacts=artifact,
            epochs=n,training_seconds=training_seconds,elapsed_seconds=time.monotonic()-start,
            best_epoch=int(np.argmin(history['val_loss']))+1,weights_sha256=weight_hash(loaded)))
    except BaseException:
        with (out/'FAIL.txt').open('x',encoding='utf-8') as stream:
            stream.write(traceback.format_exc())
        raise


def receipt_for_fit(root,task,pin,mode):
    v=verified_attempt(root,task,pin,mode)
    c.need(v is not None,f'Missing verified task {task["task"]}')
    p,r=v
    return dict(task=task['task'],receipt=p.relative_to(root).as_posix()+'/COMPLETE.json',sha256=c.sha(p/'COMPLETE.json'))


def validate_pilot(pin,commitment,tasks):
    root=c.guard_root(c.PILOT)
    r=c.read(c.pinned(root,'PILOT_SEAL.json',commitment))
    c.need(r==dict(status='PILOT_ENGINEERING_COMPLETE',pin=pin,models=[receipt_for_fit(root,t,pin,'pilot') for t in tasks]),
           'Pilot seal mismatch')


def validate_train(pin,commitment,tasks):
    root=c.guard_root(c.RUN)
    r=c.read(c.pinned(root,'TRAIN_SEAL.json',commitment))
    c.need(r['status']=='FORMAL_100_FITS_SEALED' and r['pin']==pin
           and r['models']==[receipt_for_fit(root,t,pin,'formal') for t in tasks],'Formal training seal mismatch')
    return r


def stage(args,locked,root,tasks):
    pilot=[t for t in tasks if t['outer']=='0' and t['seed']=='1']
    mode=args.stage
    if mode=='pilot':
        tasks=pilot
        c.need(not args.pilot_sha and not args.retry and not args.resume,'Pilot is one independent engineering run')
    else:
        c.need(args.pilot_sha,'Reviewed pilot seal SHA-256 required')
        validate_pilot(args.pin,args.pilot_sha,pilot)
        header=root/'TRAIN_RUN.json'
        contract=dict(pin=args.pin,pilot_sha256=args.pilot_sha)
        if header.exists():
            c.need((args.resume or args.retry) and c.read(header)==contract,'Explicit same-run resume required')
        else:
            c.need(not args.resume and not args.retry,'Formal run has not started')
            c.write(header,contract)
        c.need(not (root/'TRAIN_SEAL.json').exists(),'Formal training already sealed')
    selected=[t for t in tasks if t['task']==args.retry] if args.retry else tasks
    c.need(bool(selected),'Unknown retry task')
    if args.retry:
        t=selected[0]
        c.need(attempts(root,t) and verified_attempt(root,t,args.pin,mode) is None,'Retry requires a retained incomplete attempt')
    pending=[]
    for task in selected:
        if verified_attempt(root,task,args.pin,mode) is None:
            c.need(args.retry or not attempts(root,task),f'Incomplete task retained: {task["task"]}')
            pending.append(task)
    if pending:
        tf,env,devices,weights=gpu_environment()
        p=c.protocol(locked)
        c.check_protocol(p)
        for task in pending:
            fit_one(tf,p,env,devices,weights,locked,args.pin,root,task,mode,bool(args.retry))
    if args.retry:
        return
    records=[receipt_for_fit(root,t,args.pin,mode) for t in tasks]
    if mode=='pilot':
        name='PILOT_SEAL.json'
        result=dict(status='PILOT_ENGINEERING_COMPLETE',pin=args.pin,models=records)
    else:
        name='TRAIN_SEAL.json'
        result=dict(status='FORMAL_100_FITS_SEALED',pin=args.pin,pilot_sha256=args.pilot_sha,models=records)
    c.write(root/name,result)
    print(name,c.sha(root/name),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('pilot','formal'))
    p.add_argument('--pin',required=True)
    p.add_argument('--approve',required=True)
    p.add_argument('--pilot-sha')
    exclusive=p.add_mutually_exclusive_group()
    exclusive.add_argument('--resume',action='store_true')
    exclusive.add_argument('--retry')
    a=p.parse_args()
    c.need(a.approve==f'PHASE5_{a.stage.upper()}_AUTHORIZED','Independent stage approval required')
    locked=c.lock(a.pin)
    root=c.guard_root(c.PILOT if a.stage=='pilot' else c.RUN)
    import fcntl
    root.mkdir(parents=True,exist_ok=True)
    with (root/'training.lock').open('a') as mutex:
        fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
        receipt=root/'execution_receipts'
        receipt.mkdir(exist_ok=True)
        prefix=f'{a.stage}_{time.time_ns()}'
        baseline=c.validate_sources()
        c.write(receipt/f'{prefix}_before.json',baseline)
        try:
            stage(a,locked,root,c.rows(c.HOME/'locked/tasks.csv'))
        finally:
            c.write(receipt/f'{prefix}_after.json',c.validate_sources())


if __name__=='__main__':
    main()

