"""Build disjoint whole-study Mayo shards from the native recording reader and run public splits."""
import hashlib,itertools,json,os,runpy,sys,time
from pathlib import Path
import joblib,numpy as np
from functools import lru_cache
r=Path(__file__).resolve().parents[1]
out=r/'cold-1210'; os.umask(0o077)
op,arm=sys.argv[1:3]
assert arm in ('scalar','batched')
w=out/'private-mayo-v2'/arm;w.mkdir(exist_ok=True,parents=True)
cfg=json.loads((r/'config-full-after.json').read_text());cfg['CACHE_DIR']=str(w/('native' if op=='build' else 'benchmark-cache'))
site=Path('/tmp')/f'mayo-site-{os.getpid()}.json';site.write_text(json.dumps(cfg))
os.environ.update(NEURALBENCH_CONFIG=str(site),PROFILE_EXTRA_DATA=str(r.parent/'shared_data/studies'))
os.environ.pop('PROFILE_TIMELINE_JOBS',None)
import mne,pandas as pd
import logging,warnings
mne.set_log_level("ERROR");logging.getLogger("neuralset").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message="filter_length .*")
from neuralbench.experiment_config import build_experiment_configs
from neuralbench.main import Experiment
from neuralfetch.studies.nejedly2020multicenter import Nejedly2020MulticenterMayo
cfg=build_experiment_configs('ieeg','clinical_event',cluster=None,quiet=True)[0]
cfg.update({'data.study.source.path':os.environ['PROFILE_EXTRA_DATA'],'data.neuro.mne_cpus':1,'data.study.source.timelines.infra':None})
exp=Experiment(**cfg);obj=exp.data.neuro;study=exp.data.study.steps['source']
assert type(study)==Nejedly2020MulticenterMayo and study.query is None
rows=list(study.iter_timelines());assert len(rows)==155182
groups=[list(ts) for k,ts in itertools.groupby(rows,key=lambda tl:tl['contact'])]
assert len(groups)==len({g[0]['contact'] for g in groups})==257
count=len(groups);scratch=Path('/tmp/mayo-work');scratch.mkdir(exist_ok=True)
def read(path):return json.loads(path.read_text())
def flat_hash(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).digest()
def meta_hash(ta):
    h=hashlib.sha256()
    for k,v in sorted(ta.header.items()):
        h.update(k.encode())
        if isinstance(v,np.ndarray):
            if v.dtype.kind=='O':h.update(repr(v.tolist()).encode())
            else:h.update(flat_hash(v))
            h.update(str((v.shape,str(v.dtype))).encode())
        else:h.update(repr(v).encode())
    h.update(repr((ta.data.shape,str(ta.data.dtype),ta.frequency,ta.start)).encode())
    return h.digest()
def batch_filter(ts):
    assert not any((obj.reference,obj.apply_proj,obj.drop_bads,obj.fill_non_finite))
    assert obj.__class__.__name__=='IeegExtractor' and obj.filter_method=='fir'
    raws=[e.read() for e in ts]
    for raw in raws:
        obj._pick_channels(raw,obj.picks);raw.load_data()
        assert raw.n_times==raws[0].n_times and raw.info['sfreq']==raws[0].info['sfreq']
        assert not any(str(a).lower().startswith(('edge','bad_acq_skip')) for a in raw.annotations.description)
    packed=np.concatenate([raw._data for raw in raws])
    names=[str(i) for i in range(len(packed))]
    pack=mne.io.RawArray(packed,mne.create_info(names,raws[0].info['sfreq'],'seeg'),verbose=False)
    pack=obj._notch_filter(pack,obj.notch_filter,obj.mne_cpus)
    pack=obj._band_filter(pack,obj.filter,obj.on_filter_too_long,obj.mne_cpus,obj.filter_method,obj.iir_params)
    i=0
    for raw,e in zip(raws,ts,strict=True):
        n=len(raw.ch_names);raw._data=pack._data[i:i+n];i+=n
        with raw.info._unlock():
            raw.info['highpass']=pack.info['highpass'];raw.info['lowpass']=pack.info['lowpass']
        yield off_filters._preprocess_raw(raw,e)
if op=='build':
    lane,lanes=map(int,sys.argv[3:5]);assert 0<=lane<lanes
    off_filters=obj.model_copy(update={'filter':None,'notch_filter':None})
    cache=obj.infra.cache_dict;existing=set(cache)
    ticks=time.monotonic()
    for i in range(lane,count,lanes):
        done=w/f'contact-{i:03d}.json';frames_path=w/f'frames-{i:03d}.joblib'
        if done.exists():assert frames_path.is_file();continue
        ts=groups[i];digs={k:hashlib.sha256() for k in ('keys','samples','headers','frames','schema')}
        signals=0;frames=[];events=[];start=time.monotonic()
        def save():
            global signals
            if not events:return
            arrays=batch_filter(events) if arm=='batched' else (obj._preprocess_raw(e.read(),e) for e in events)
            for event,ta in zip(events,arrays,strict=True):
                key=event._splittable_event_uid();sh=flat_hash(ta.data);mh=meta_hash(ta)
                if key in existing:
                    cached=cache[key];assert flat_hash(cached.data)==sh and meta_hash(cached)==mh
                else:cache[key]=ta;existing.add(key)
                digs['keys'].update(key.encode());digs['samples'].update(sh);digs['headers'].update(mh)
                signals+=1
            events.clear()
        with cache.write():
            for tl in ts:
                df=study._load_one(tl);frames.append(df)
                digs['frames'].update(pd.util.hash_pandas_object(df,index=True).values.tobytes())
                digs['schema'].update(repr((list(df.dtypes.items()),df.attrs,type(df.index))).encode())
                es=obj._event_types_helper.extract(df);assert len(es)==1;events.extend(es)
                if len(events)==16:save()
            save()
        assert signals==len(ts)
        temp=frames_path.with_suffix('.tmp');joblib.dump((ts,frames),temp,compress=1);temp.replace(frames_path)
        record=dict(index=i,n=signals,rows=sum(map(len,frames)),seconds=time.monotonic()-start,**{k:v.hexdigest() for k,v in digs.items()})
        temp=done.with_suffix('.tmp');temp.write_text(json.dumps(record));temp.replace(done)
        print(i,len(ts),round(record['seconds'],1),flush=True)
elif op=='eval':
    paths=[w/f'contact-{i:03d}.json' for i in range(count)]
    from exca.cachedict import CacheDict
    from neuralset import quantize
    from collections import Counter
    assert obj.store_dtype=='float16'
    target=obj.infra.cache_dict
    first=w/'native'/target.folder.relative_to(w/'benchmark-cache')
    check={};left=set(range(count));published=set(target);started=time.monotonic()
    def hash_public(ta):
        h=hashlib.sha256();h.update(flat_hash(np.asarray(ta.data)))
        for k,v in sorted(ta.header.items()):
            h.update(k.encode());h.update(flat_hash(np.asarray(v)) if hasattr(v,'shape') else repr(v).encode())
        h.update(repr((float(ta.frequency),ta.start,ta.duration)).encode());return h.hexdigest()
    while left:
        idle=True
        for i in sorted(left):
            done=w/f'contact-{i:03d}.json';pack_done=w/f'packed-{i:03d}.json'
            if not done.exists():continue
            if pack_done.exists():
                status=read(pack_done);assert status['n']==read(done)['n'];left.remove(i);continue
            info=read(done)
            if info.get('placement')=='node-local':
                from mayo_local_headers import seal_native_contact
                seal_native_contact(first,i,info['n'])
            src_cache=CacheDict(folder=first,keep_in_ram=False,cache_type=target.cache_type)
            tls,frames=joblib.load(w/f'frames-{i:03d}.joblib');assert tls==groups[i];aggregate=hashlib.sha256();keys=[]
            with src_cache.frozen_cache_folder(),target.write():
                for frame in frames:
                    event,=obj._event_types_helper.extract(frame);key=event._splittable_event_uid();keys.append(key)
                    if key in published:continue
                    ta=src_cache[key];ta.data=quantize.Float16StoredArray(np.asarray(ta.data))
                    ta.header={k:np.asarray(v) if hasattr(v,'shape') else v for k,v in ta.header.items()}
                    target[key]=ta;published.add(key)
            with target.frozen_cache_folder():
                for key in keys:aggregate.update(bytes.fromhex(hash_public(target[key])))
            if i%64==0:
                # Independent stock native _get_data path, including Exca round-trip.
                orig=obj.model_dump();orig['infra']['folder']=str(scratch/'canonical-spot');(scratch/'canonical-spot').mkdir(exist_ok=True)
                probe=type(obj)(**orig);event,=obj._event_types_helper.extract(frames[len(frames)//2]);native,=probe._get_data([event]);key=event._splittable_event_uid()
                assert hash_public(native)==hash_public(target[key]);check[str(i)]='stock-cache exact'
            status=dict(n=len(keys),decoded=aggregate.hexdigest(),stock_check=(i%64==0))
            temp=pack_done.with_suffix('.tmp');temp.write_text(json.dumps(status));temp.replace(pack_done)
            left.remove(i);idle=False;print('packed',i,len(keys),flush=True)
        if left and idle:time.sleep(10)
    assert len(target)==155182
    entries=[read(w/f'packed-{i:03d}.json') for i in range(count)];assert all(x['stock_check'] for x in entries[::64]);assert sum(x['n'] for x in entries)==155182
    packed_digest=hashlib.sha256(''.join(x['decoded'] for x in entries).encode()).hexdigest()

    entries=[read(p) for p in paths];assert sum(x['n'] for x in entries)==155182
    pos={study._to_timeline_string(t):(i,j) for i,ts in enumerate(groups) for j,t in enumerate(ts)}
    assert len(pos)==155182
    @lru_cache(maxsize=3)
    def load(i):return joblib.load(w/f'frames-{i:03d}.joblib')
    def fetch(self,t):
        i,j=pos[self._to_timeline_string(t)];tls,frames=load(i);assert tls[j]==t;return frames[j]
    Nejedly2020MulticenterMayo._load_one=fetch
    from neuralbench import experiment_config
    original=experiment_config.build_experiment_configs
    def build(*a,**kw):
        configs=original(*a,**kw)
        for c in configs:c['data.study.source.timelines.infra']=None
        return configs
    experiment_config.build_experiment_configs=build
    dest=out/f'mayo-{arm}-full.json'
    sys.argv=[str(r/'suite_probe.py'),'ieeg','clinical_event','',str(dest)]
    runpy.run_path(sys.argv[0],run_name='__main__')
    result=read(dest);assert result['status']=='ok',result.get('error')
    assert result['query'] is None and result['batch_limit'] is None
    assert all(result['predictions'][k]['n']==n for k,n in result['counts'].items())
    result.update(source_clips=155182,contacts=257,public_selection=True,decoded_cache_digest=packed_digest,cache_dtype=obj.store_dtype,stock_cache_round_trip_contacts=5)
    dest.write_text(json.dumps(result,indent=2))
else:raise ValueError(op)
