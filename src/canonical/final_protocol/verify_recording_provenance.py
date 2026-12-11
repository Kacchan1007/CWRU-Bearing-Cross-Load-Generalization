"""Phase 1B: read-only CWRU provenance verification and window planning.
Run from project root: python -u final_protocol/verify_recording_provenance.py
Default downloads official references into a NEW report directory. --offline
performs local checks only; --reference-dir accepts previously downloaded numeric MATs
as unverified references (not proof of official origin). No training or data edits.
"""
import argparse, hashlib, json, re, sys, time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urlparse
import numpy as np
import pandas as pd
from scipy.io import loadmat

N=1024
FS=48000
IDS={'Normal':[97,98,99,100], 'Ball_007':[122,123,124,125],
     'Ball_014':[189,190,191,192], 'Ball_021':[226,227,228,229],
     'IR_007':[109,110,111,112], 'IR_014':[174,175,176,177],
     'IR_021':[213,214,215,217], 'OR_007':[135,136,137,138],
     'OR_014':[201,202,203,204], 'OR_021':[238,239,240,241]}
CLASSES=sorted(IDS)
BASE='https://engineering.case.edu/sites/default/files/'
FAULT_PAGE='https://engineering.case.edu/bearingdatacenter/48k-drive-end-bearing-fault-data'
NORMAL_PAGE='https://engineering.case.edu/bearingdatacenter/normal-baseline-data'
PAPER='https://doi.org/10.1016/j.ymssp.2015.04.021'

def sha(b): return hashlib.sha256(b).hexdigest()
def file_hash(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def name(c,l):
    if c=='Normal': return f'Normal_{l}.mat'
    a,b=c.split('_'); a={'Ball':'B','IR':'IR','OR':'OR'}[a]
    return f'{a}{b}{"@6" if a=="OR" else ""}_{l}.mat'

def channels(p):
    m=loadmat(p)
    return {k:np.asarray(v).reshape(-1) for k,v in m.items() if re.fullmatch(r'X\d+_DE_time',k)},m

def select(ch,c,l):
    expected=f'X{IDS[c][l]:03d}_DE_time'
    if expected in ch: return expected
    # Official 174 may carry internal ID 173; do not assume equivalence.
    if c=='IR_014' and l==0 and 'X173_DE_time' in ch: return 'X173_DE_time'
    raise ValueError(f'Expected {expected}; available {list(ch)}')

def greedy(starts):
    chosen=[]; end=-1
    for i in np.argsort(starts,kind='stable'):
        s=int(starts[i])
        if s>=end: chosen.append(int(i)); end=s+N
    return np.asarray(chosen,dtype=int)

def fetch(id,path):
    url=BASE+str(id)+'.mat'
    for attempt in range(2):
        try:
            with urlopen(Request(url,headers={'User-Agent':'Mozilla/5.0 CWRU research provenance audit'}),timeout=45) as r:
                final=r.geturl(); u=urlparse(final)
                if u.scheme!='https' or u.hostname!='engineering.case.edu': raise ValueError('Unexpected redirect '+final)
                data=r.read(64*1024*1024+1)
                if len(data)>64*1024*1024: raise ValueError('Reference exceeds size limit')
            path.write_bytes(data)
            channels(path) # reject HTML or malformed file
            return final
        except Exception as e:
            path.unlink(missing_ok=True); last=e
            if attempt==0: time.sleep(1)
    raise RuntimeError(str(last))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path)
    mode=ap.add_mutually_exclusive_group(); mode.add_argument('--offline',action='store_true'); mode.add_argument('--reference-dir',type=Path)
    a=ap.parse_args()
    here=Path(__file__).resolve().parent
    root=(a.root or (here if (here/'processed').is_dir() else here.parent)).resolve()
    if not (root/'processed').is_dir(): sys.exit('Cannot locate processed/. Use --root.')
    out=root/'final_protocol'/'provenance'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True)
    refs=out/'official_reference'; refs.mkdir()
    raw_dirs=[root/'48k Drive End Bearking Fault Data',root/'Normal Baseline Data']
    paths={}
    for d in raw_dirs:
        for p in d.rglob('*.mat'): paths.setdefault(p.name,[]).append(p)
    rows=[]; candidates=[]; hashes=[]
    for l in range(4):
        p=root/'processed'/f'CWRU_48k_load_{l}_CNN_data.npz'
        with np.load(p,allow_pickle=False) as z:
            X=z['data'].reshape(-1,N); labels=z['labels'].astype(str); ids=z['label_ids']; starts=z['window_start']; sources=z['source_file'].astype(str)
            if len(X)!=4600 or list(z['class_names'].astype(str))!=CLASSES or not np.array_equal(labels,np.asarray(CLASSES)[ids]) or not np.all(z['load_hp']==l): raise ValueError(f'Invalid NPZ metadata: {p}')
            if starts.shape!=(len(X),) or not np.issubdtype(starts.dtype,np.integer): raise ValueError('Invalid window starts')
            npz_fs=int(z['sampling_rate_hz'])
        hashes.append({'load':l,'npz':str(p),'sha256':file_hash(p)})
        for c in CLASSES:
            id=IDS[c][l]; filename=name(c,l); idx=np.flatnonzero(labels==c); s=starts[idx]
            r=dict(load=l,class_name=c,source_file=filename,official_id=id,official_url=BASE+str(id)+'.mat',official_table=NORMAL_PAGE if c=='Normal' else FAULT_PAGE,sampling_rate_reference=PAPER,documented_fs_hz=FS,npz_fs_hz=npz_fs,local_status='FAIL',reference_status='NOT_CHECKED',sampling_status='UNVERIFIED',notes='')
            try:
                if len(idx)!=460 or not np.all(sources[idx]==filename) or len(np.unique(s))!=460: raise ValueError('Unexpected window source/count/duplicate start')
                matches=paths.get(filename,[])
                if len(matches)!=1: raise ValueError(f'Expected one local MAT, found {len(matches)}')
                local=matches[0]; ch,m=channels(local); key=select(ch,c,l); sig=ch[key]; sig32=sig.astype(np.float32)
                if not np.isfinite(sig).all() or np.min(s)<0 or np.max(s)+N>len(sig): raise ValueError('Nonfinite signal or invalid window bounds')
                if not np.array_equal(X[idx],sig32[s[:,None]+np.arange(N)]): raise ValueError('NPZ windows differ from MAT')
                keep=greedy(s); dif=np.diff(np.sort(s)); overlaps=np.maximum(0,N-dif)/N
                rpm=m.get(key.split('_')[0]+'RPM',np.array([]))
                r.update(local_status='PASS',local_path=str(local),local_sha256=file_hash(local),local_de_key=key,local_de_keys=';'.join(ch),signal_length=len(sig),signal_sha256_float64=sha(np.asarray(sig,dtype='<f8').tobytes()),rpm=str(np.asarray(rpm).ravel().tolist()),duration_if_48k_s=len(sig)/FS,raw_nonoverlap_capacity=len(sig)//N,existing_nonoverlap_capacity=len(keep),mean_adjacent_overlap=float(overlaps.mean()),npz_window_match=True)
                for j in keep: candidates.append(dict(load=l,class_name=c,source_file=filename,sample_index=int(idx[j]),window_start=int(s[j])))
                if not a.offline:
                    try:
                        ref=(a.reference_dir/f'{id}.mat') if a.reference_dir else refs/f'{id}.mat'
                        final_url='' if a.reference_dir else fetch(id,ref)
                        rc,rm=channels(ref); rk=select(rc,c,l); rs=rc[rk]
                        equal=bool(np.array_equal(sig,rs)); samekey=key==rk
                        r.update(reference_path=str(ref),reference_url_final=final_url,reference_sha256=file_hash(ref),reference_de_key=rk,reference_de_keys=';'.join(rc),reference_signal_length=len(rs),reference_signal_exact_match=equal,reference_file_exact_match=r['local_sha256']==file_hash(ref))
                        if not equal or not samekey: r['reference_status']='MISMATCH'; r['notes']='Reference DE signal or selected key differs; investigate before changing data.'
                        elif a.reference_dir: r['reference_status']='MATCH_USER_REFERENCE'; r['notes']='Reference origin not independently authenticated.'
                        else:
                            r['reference_status']='MATCH_OFFICIAL_DE'; r['sampling_status']='DOCUMENTED_48K_MATCHED_RECORDING' if npz_fs==FS else 'NPZ_FS_MISMATCH'; r['duration_documented_s']=len(sig)/FS
                        if key!=f'X{id:03d}_DE_time': r['notes']+=' Internal ID differs from official download ID; retained explicitly.'
                    except Exception as e: r['reference_status']='UNAVAILABLE'; r['notes']=str(e)
                if npz_fs!=FS: r['sampling_status']='NPZ_FS_MISMATCH'
            except Exception as e: r['notes']=str(e)
            rows.append(r); print(f'[{len(rows):02d}/40] L{l} {c}: {r["local_status"]} / {r["reference_status"]}',flush=True)
            pd.DataFrame(rows).to_csv(out/'recording_provenance.csv',index=False,encoding='utf-8-sig')
    df=pd.DataFrame(rows); pd.DataFrame(hashes).to_csv(out/'npz_hashes.csv',index=False)
    cd=pd.DataFrame(candidates,columns=['load','class_name','source_file','sample_index','window_start']); cd.to_csv(out/'nonoverlap_indices.csv',index=False,encoding='utf-8-sig')
    complete=len(df)==40 and (df.local_status=='PASS').all()
    balanced=[]; cap=0
    if complete:
        cap=int(df.existing_nonoverlap_capacity.min())
        for _,g in cd.groupby(['load','class_name'],sort=True):
            g=g.sort_values('window_start'); pos=np.linspace(0,len(g)-1,cap,dtype=int); balanced.append(g.iloc[pos])
        bal=pd.concat(balanced,ignore_index=True)
        assert len(bal)==40*cap
        for _,g in bal.groupby(['load','class_name']): assert np.all(np.diff(g.window_start)>=N)
        bal.to_csv(out/'balanced_nonoverlap_indices.csv',index=False,encoding='utf-8-sig')
        df.groupby('load').agg(recordings=('class_name','size'),shortest_signal=('signal_length','min'),longest_signal=('signal_length','max'),mean_adjacent_overlap=('mean_adjacent_overlap','mean'),min_existing_nonoverlap=('existing_nonoverlap_capacity','min'),total_existing_nonoverlap=('existing_nonoverlap_capacity','sum')).to_csv(out/'load_summary.csv')
    bad=(~df.local_status.eq('PASS') | df.reference_status.eq('MISMATCH') | df.sampling_status.eq('NPZ_FS_MISMATCH')).sum()
    verified=int(df.sampling_status.eq('DOCUMENTED_48K_MATCHED_RECORDING').sum())
    verdict='FAIL_REVIEW' if bad else ('DOCUMENTED_PROVENANCE_PASS' if verified==40 else 'REVIEW_REQUIRED')
    summary=f'VERDICT: {verdict}\nLocal checks passed: {int(df.local_status.eq("PASS").sum())}/40\nOfficial DE matches: {verified}/40\nReference statuses: {df.reference_status.value_counts().to_dict()}\nGlobal balanced nonoverlap cap per class/load: {cap}\nBalanced total: {40*cap}\nNonoverlap indices are from existing NPZ, not newly extracted. Greedy earliest finish maximizes count for equal-length intervals; balanced subset evenly selects by position without model predictions. No independence claim.\n48 kHz is documented in Smith & Randall (2015), Appendix A tables A1/A3; not directly measured. Official match confirms source correspondence, not hardware clock calibration.\nNo models trained or inferred; no existing files modified.\n'
    (out/'provenance_summary.txt').write_text(summary,encoding='utf-8')
    (out/'verification_config.json').write_text(json.dumps({'utc':datetime.now(timezone.utc).isoformat(),'root':str(root),'mode':'offline' if a.offline else 'user_reference' if a.reference_dir else 'official_download','window_size':N,'ids':IDS,'fault_page':FAULT_PAGE,'normal_page':NORMAL_PAGE,'paper':PAPER,'script_sha256':file_hash(Path(__file__))},indent=2),encoding='utf-8')
    print(summary); print('Output:',out)
    return 2 if bad else 0

if __name__=='__main__': sys.exit(main())
