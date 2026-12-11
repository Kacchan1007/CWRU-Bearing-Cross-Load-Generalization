"""Source pins and lifecycle contracts. TensorFlow imports occur only inside stage work."""
import csv
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

HOME=Path(__file__).resolve().parent
OUT=HOME.parent
SEALED=OUT/'CWRU_integrated/CWRU_Load_Generalization_Project'
DESIGN=OUT/'CWRU_phase4c2c_closeout_phase5'
SOURCE='final_protocol/run_final_ablation.py'
SPLIT='final_protocol/outputs/split_audit/split_assignment.csv'
PHASE1='final_protocol/sensitivity/20261202_001615_128434'
LOADS=(0,1,2,3)
SEEDS=(1,7,21,42,123)
SUBSETS=('original','nonoverlap','balanced_nonoverlap')
RUN='phase5_formal_v1'
PILOT='phase5_engineering_v1'


def need(ok,msg):
    if not ok:
        raise RuntimeError(msg)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def canonical(value):
    return (json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def write(path,value):
    with path.open('xb') as f:
        f.write(canonical(value))


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def csvwrite(path,records):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def pinned(root,rel,h):
    p=root/rel
    need(p.resolve()==p and p.is_relative_to(root) and p.is_file() and sha(p)==h,f'Pin/path differs: {rel}')
    return p


def dataset(l):
    return f'processed/CWRU_48k_load_{l}_CNN_data.npz'


def lock(pin):
    p=pinned(HOME,'LOCK.json',pin)
    data=read(p)
    need(data['status']=='PHASE5_PREPARATION_ONLY','Wrong Phase5 lock')
    for rel,h in data['workspace'].items():
        pinned(HOME,rel,h)
    pinned(SEALED,'manifests/SHA256.csv',data['sealed_manifest_sha256'])
    return data


def source(lock,rel):
    return pinned(SEALED,rel,lock['source'][rel])


def protocol(lock):
    p=source(lock,SOURCE)
    spec=importlib.util.spec_from_file_location('phase5_locked_final_ablation',p)
    m=importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode=True
    spec.loader.exec_module(m)
    return m


def snapshot():
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(DESIGN))
    try:
        from protect_sources import snapshot as previous
        observed=previous()
    finally:
        sys.path.remove(str(DESIGN))
    baseline=read(DESIGN/'source_after.json')
    need(observed==baseline==read(DESIGN/'source_before.json'),'Phase4C2C closeout sources changed')
    contents={p.relative_to(DESIGN).as_posix():sha(p) for p in sorted(DESIGN.rglob('*')) if p.is_file()}
    receipt=read(DESIGN/'REVIEW_RECEIPT.json')
    need(contents[receipt['archive']]==receipt['archive_sha256'],'Closeout ZIP changed')
    return dict(previous=observed,closeout=contents)


def validate_sources():
    baseline=read(HOME/'source_before.json')
    s=snapshot()
    need(s==baseline,'Phase5 protected sources changed')
    return s


def check_protocol(p):
    from models import LABELS
    need((p.BATCH_SIZE,p.EPOCHS,p.LEARNING_RATE,p.VAL_MONITOR,p.EARLY_STOPPING_PATIENCE,p.LR_PATIENCE)
         ==(64,50,.001,'val_loss',8,3) and tuple(p.CLASS_NAMES)==LABELS
         and tuple(p.ALL_LOADS)==LOADS and tuple(p.SEEDS)==SEEDS and p.ENABLE_DETERMINISM,
         'Historical training constants differ')


def guard_root(run):
    p=HOME/'runs'/run
    need(p.resolve()==p and p.is_relative_to(HOME),'Unsafe run path')
    return p

