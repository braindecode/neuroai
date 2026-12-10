"""Compare immutable NeuroAI revisions on every Mayo source clip through each revision's stock cache and model."""
import hashlib,itertools,json,logging,os,runpy,shutil,sys,time,warnings
from functools import lru_cache
from pathlib import Path
r=Path(__file__).resolve().parents[1];out=r/'cold-1210';scratch=Path('/tmp/mayo-stock');scratch.mkdir(exist_ok=True);os.umask(0o077)
labels={'original':'2e0dc209e02e21f269f7cdce2a74026faac4ca4a','fork':'9cbcdeb931db455fa74ac49f77f527110371449b'}
if sys.argv[1]=='stage':
    src=r.parent/'shared_data/studies/Nejedly2020MulticenterMayo';dest=scratch/'studies'/src.name;dest.parent.mkdir(exist_ok=True)
    t=time.monotonic();shutil.copytree(src,dest,copy_function=shutil.copyfile);dt=time.monotonic()-t;fs=[p for p in dest.rglob('*') if p.is_file()];(out/'mayo-stock-staging.json').write_text(json.dumps(dict(s=dt,files=len(fs),bytes=sum(p.stat().st_size for p in fs))));sys.exit(0)
arm=sys.argv[2];assert arm in labels;site=scratch/f'{arm}-site-{os.getpid()}.json';w=scratch/arm;w.mkdir(exist_ok=True);src=(scratch/'source'/arm).resolve();assert src.is_dir()
assert [Path(path).resolve().parent for path in sys.path[1:3]]==[src,src]
cfg=json.loads((r/'config-full-after.json').read_text());cfg['CACHE_DIR']=str(w/'native');site.write_text(json.dumps(cfg));os.environ.update(NEURALBENCH_CONFIG=str(site),PROFILE_EXTRA_DATA=str(scratch/'studies'))
import joblib,mne,numpy as np,pandas as pd,torch
from neuralbench.experiment_config import build_experiment_configs
from neuralbench.main import Experiment
from neuralfetch.studies.nejedly2020multicenter import Nejedly2020MulticenterMayo
from neuralset.extractors.neuro import IeegExtractor
import neuralset,neuralfetch,neuralbench,neuraltrain
for pkg in (neuralset,neuralfetch,neuralbench,neuraltrain):assert src in Path(pkg.__file__).resolve().parents
torch.set_num_threads(1);mne.set_log_level('ERROR');logging.disable(logging.WARNING);warnings.filterwarnings('ignore',message='filter_length .*')
base=build_experiment_configs('ieeg','clinical_event',cluster=None,quiet=True)[0];base.update({'data.study.source.path':str(scratch/'studies'),'data.neuro.mne_cpus':1,'data.study.source.timelines.infra':None});exp=Experiment(**base);study=exp.data.study.steps['source'];obj=exp.data.neuro
assert type(study)==Nejedly2020MulticenterMayo and study.query is None and type(obj)==IeegExtractor and obj.store_dtype=='float16'
rows=list(study.iter_timelines());groups=[list(ts) for _,ts in itertools.groupby(rows,key=lambda t:t['contact'])];assert len(rows)==155182 and len(groups)==len({g[0]['contact'] for g in groups})==257

def atomic(p,x):
    tmp=p.with_suffix('.new');tmp.write_text(json.dumps(x,indent=2));tmp.replace(p)

def ta_hash(ta):
    h=hashlib.sha256();h.update(np.ascontiguousarray(ta.data).tobytes());h.update(repr((ta.ch_names,float(ta.frequency),ta.start,ta.duration)).encode())
    for k,v in sorted(ta.header.items()):
        h.update(k.encode());h.update(np.asarray(v).tobytes() if hasattr(v,'shape') else repr(v).encode())
    return h.digest()

if sys.argv[1]=='build':
    lane=int(sys.argv[3]);assert 0<=lane<4;start=time.monotonic();record=[];lane_size=0
    for i in range(lane,len(groups),4):
        ts=groups[i];events=[];frames=[];dig={k:hashlib.sha256() for k in ('keys','frames','schema','decoded')};t=time.monotonic()
        for tl in ts:
            df=study._load_one(tl);frames.append(df);dig['frames'].update(pd.util.hash_pandas_object(df,index=True).values.tobytes());dig['schema'].update(repr((df.dtypes.to_list(),df.columns.to_list(),df.attrs,type(df.index))).encode());es=obj._event_types_helper.extract(df);assert len(es)==1;events.extend(es)
        prep=time.monotonic()-t;t=time.monotonic()
        for e,ta in zip(events,obj._get_data(events),strict=True):dig['keys'].update(e._splittable_event_uid().encode());dig['decoded'].update(ta_hash(ta))
        dt=time.monotonic()-t;info=dict(i=i,n=len(ts),frame_s=prep,cache_s=dt,**{k:v.hexdigest() for k,v in dig.items()});record.append(info);lane_size+=len(ts)
        joblib.dump((ts,frames),w/f'contact-{i:03d}.joblib',compress=1);atomic(w/f'contact-{i:03d}.json',info)
        atomic(out/f'mayo-stock-{arm}-lane-{lane}.json',dict(sha=labels[arm],arm=arm,lane=lane,seconds=time.monotonic()-start,clips=lane_size,contacts=record,complete=i+4>=len(groups)))
elif sys.argv[1] in ('eval','compact'):
    assembly=sys.argv[1]
    records=[json.loads((w/f'contact-{i:03d}.json').read_text()) for i in range(257)];assert sum(x['n'] for x in records)==155182 and len(obj.infra.cache_dict)==155182
    pos={study._to_timeline_string(t):(i,j) for i,ts in enumerate(groups) for j,t in enumerate(ts)};assert len(pos)==155182
    @lru_cache(maxsize=3)
    def load(i):return joblib.load(w/f'contact-{i:03d}.joblib')
    def lookup(self,t):
        i,j=pos[self._to_timeline_string(t)];tls,frames=load(i);assert tls[j]==t;return frames[j]
    Nejedly2020MulticenterMayo._load_one=lookup
    if assembly=='compact':
        # Retry after a standard gather exceeds the memory bound. Whole native frames and order are preserved.
        original_branches=Nejedly2020MulticenterMayo.branches
        def compact_branches(self,item):
            assert original_branches(self,item)==rows
            return [ts[0] for ts in groups]
        def compact_take(self,item,branch):
            i,j=pos[self._to_timeline_string(branch)];assert j==0
            tls,frames=load(i);assert tls==groups[i]
            return pd.concat(frames,ignore_index=True)
        Nejedly2020MulticenterMayo.branches=compact_branches
        Nejedly2020MulticenterMayo.take=compact_take
    from neuralbench import experiment_config
    build=experiment_config.build_experiment_configs
    def configure(*a,**kw):
        confs=build(*a,**kw)
        for c in confs:c['data.study.source.timelines.infra']=None
        return confs
    experiment_config.build_experiment_configs=configure
    dest=out/f'mayo-stock-{arm}-full.json';sys.argv=[str(r/'suite_probe.py'),'ieeg','clinical_event','',str(dest)]
    runpy.run_path(sys.argv[0],run_name='__main__');result=json.loads(dest.read_text());assert result['status']=='ok' and result['query'] is None and result['effective_query'] is None and result['batch_limit'] is None
    assert all(result['predictions'][k]['n']==n for k,n in result['counts'].items());assert sum(result['counts'].values())==113260
    result.update(assembly=assembly,sha=labels[arm],source_clips=155182,contacts=257,stock_cache_clips=155182,store_dtype=obj.store_dtype)
    for key in ('keys','decoded','schema','frames'):result['source_'+key]=hashlib.sha256(''.join(x[key] for x in records).encode()).hexdigest()
    atomic(dest,result)
else:raise ValueError(sys.argv)
