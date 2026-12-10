"""Measure compressed-model header JSON read amplification on standard native-extractor float16 cache entries."""
from pathlib import Path
import hashlib,importlib.metadata,json,os,sys,time
import numpy as np,orjson
from exca.cachedict import CacheDict
from exca.cachedict.handlers import Json
from neuralset.extractors.neuro import MneTimedArray
from pyinstrument import Profiler
from pyinstrument.renderers import SpeedscopeRenderer
r=Path('/voyager/ceph/groups/sdp190/bpinto/neuroai-io-20261209-xBFGoj');q=r/'cold-1210';arm,rep=sys.argv[1:];os.umask(0o077)
root=next((q/'private-mayo-v2/scalar/benchmark-cache').glob('*/*'));cache=CacheDict(folder=root,keep_in_ram=False);all_keys=sorted(cache)
d=q/'private-json-reads';d.mkdir(exist_ok=True);plan=d/'samples.json'
if not plan.exists():
    ix=np.linspace(0,len(all_keys)-1,2048,dtype=int);plan.write_text(json.dumps([all_keys[i] for i in ix]))
keys=json.loads(plan.read_text());assert len(keys)==len(set(keys))==2048 and all(k in all_keys for k in keys)
calls=lengths=0
def io():return {k:int(v) for k,v in (z.split(': ') for z in Path('/proc/self/io').read_text().splitlines())}
dig=hashlib.sha256();prof=Profiler(interval=.002) if rep=='profile' else None
if prof:prof.start()
a=io();start=time.monotonic();cpu_start=time.process_time()
for key in keys:
    x=cache[key];dig.update(key.encode());dig.update(np.asarray(x.data).tobytes())
    for k,v in sorted(x.header.items()):dig.update(k.encode());dig.update(np.asarray(v).tobytes() if hasattr(v,'shape') else repr(v).encode())
elapsed=time.monotonic()-start;b=io()
if prof:
    prof.stop();ren=SpeedscopeRenderer();ren.processors=[];doc=json.loads(prof.output(ren))
    for f in doc['shared']['frames']:
        if f.get('file'):f['file']=Path(f['file']).name
    (q/f'mayo-matched-{arm}.speedscope.json').write_text(json.dumps(doc))
import resource,socket
result=dict(node=socket.gethostname(),cpu_s=time.process_time()-cpu_start,peak_rss_B=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,source_sha256=hashlib.sha256(Path(sys.modules['neuralset.base'].__file__).read_bytes()).hexdigest(),mode=arm,trial=rep,clips=len(keys),json_reads=calls,serialized_json_B=lengths,elapsed_s=elapsed,linux_io={k:b[k]-a[k] for k in b},digest=dig.hexdigest(),exca=importlib.metadata.version('exca'),python=sys.version.split()[0],fs_blocksize=root.stat().st_blksize)
(q/f'mayo-matched-{arm}-{rep}.json').write_text(json.dumps(result,indent=2));print(result)
