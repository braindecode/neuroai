"""Measure public study event construction on true AJILE12 timelines without exporting individual records."""
import hashlib,json,resource,sys,time,tracemalloc
from pathlib import Path
import h5py,numpy as np,pandas as pd
from neuralfetch.studies.peterson2022ajile12 import Peterson2022Ajile12
from pyinstrument import Profiler
from pyinstrument.renderers import SpeedscopeRenderer
r=Path(__file__).resolve().parents[1];out=r/'cold-1210';arm,rep=sys.argv[1:];study=Peterson2022Ajile12(path=r/'extra-data');all_tls=list(study.iter_timelines());assert len(all_tls)==55
receipts=json.loads((r/'cold-1210/ajile-sha256.json').read_text());verified={x['path']:x['size'] for x in receipts if 'path' in x};assert verified
selected=[]
for i,tl in enumerate(all_tls):
    try:f=study._nwb_path(tl)
    except FileNotFoundError:continue
    rel='/'.join(f.parts[-2:]);
    if rel not in verified or f.stat().st_size!=verified[rel]:continue
    selected.append((i,tl))
assert len(selected)>=8
if rep!='full':
    plan=out/'ajile-event-selection.json'
    if not plan.exists():plan.write_text(json.dumps([selected[i][0] for i in np.linspace(0,len(selected)-1,8,dtype=int)]))
    targets=json.loads(plan.read_text());selected=[(i,tl) for i,tl in selected if i in targets];assert len(selected)==len(targets)==8
import os
from functools import wraps
orig=h5py.Dataset.__getitem__;calls=read_B=opens=wrapper_opens=raw_constructions=0
intersections=cache_slots=cache_bytes=0;chunks_touched={};geometries=set()
orig_open=h5py.File.__init__
def counted_open(self,name,*args,**kwargs):
    global opens,wrapper_opens
    if isinstance(name,(str,bytes,os.PathLike)):opens+=1
    else:wrapper_opens+=1
    return orig_open(self,name,*args,**kwargs)
h5py.File.__init__=counted_open
orig_raw=Peterson2022Ajile12._load_raw
@wraps(orig_raw)
def _load_raw(self,*args,**kwargs):
    global raw_constructions
    raw_constructions+=1
    return orig_raw(self,*args,**kwargs)
Peterson2022Ajile12._load_raw=_load_raw

def read(self,key):
    global calls,read_B,intersections,cache_slots,cache_bytes
    a=orig(self,key)
    if self.name=='/acquisition/ElectricalSeries/data':
        calls+=1;read_B+=a.nbytes;slice_,channel=key;assert channel==0 and slice_.step in (1,None)
        first,last,_=slice_.indices(self.shape[0]);height=self.chunks[0];geometries.add(tuple(self.chunks));_,cache_bytes,_=self.id.get_access_plist().get_chunk_cache()
        if last>first:
            indexes=range(first//height,(last-1)//height+1);intersections+=len(indexes)
            seen=chunks_touched.setdefault(self.file.filename,set());seen.update(indexes)
    return a
h5py.Dataset.__getitem__=read;rows=actions=0;digs=[];total=0;peak=0;profile=Profiler(interval=.003) if rep=='profile' else None
for ix,tl in selected:
    if profile:profile.start()
    tracemalloc.start();t=time.monotonic();df=study._load_one(tl);total+=time.monotonic()-t;peak=max(peak,tracemalloc.get_traced_memory()[1]);tracemalloc.stop()
    if profile:profile.stop()
    h=hashlib.sha256(pd.util.hash_pandas_object(df,index=True).values.tobytes());h.update(repr((df.dtypes.to_list(),df.columns.to_list(),df.attrs,type(df.index))).encode());digs.append((ix,h.hexdigest()));rows+=len(df);actions+=int((df.type=='Action').sum())
if profile:
    render=SpeedscopeRenderer();render.processors=[];doc=json.loads(profile.output(render));
    for f in doc['shared']['frames']:
        if f.get('file'):f['file']=Path(f['file']).name
    (out/f'ajile-final-{arm}.speedscope.json').write_text(json.dumps(doc))
report=dict(arm=arm,trial=rep,source_release=55,rdcc_bytes=cache_bytes,chunk_shapes=sorted(geometries),chunk_intersections=intersections,unique_chunks=sum(map(len,chunks_touched.values())),file_path_opens=opens,file_handle_wrappers=wrapper_opens,raw_constructions=raw_constructions,selected=len(selected),rows=rows,actions=actions,elapsed_s=total,peak_B=peak,process_rss_B=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,signal_h5_calls=calls,signal_h5_bytes=read_B,ordered_event_digests=digs,source_hash=hashlib.sha256(Path(sys.modules[study.__class__.__module__].__file__).read_bytes()).hexdigest());(out/f'ajile-final-{arm}-{rep}.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k!='ordered_event_digests'})
