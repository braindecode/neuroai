"""Full published P3 traversal using existing caches; refuse source signal preparation."""
import hashlib,json,os,resource,runpy,socket,sys,time
from pathlib import Path
r=Path('/voyager/ceph/groups/sdp190/bpinto/neuroai-io-20261209-xBFGoj')
arm,rep=sys.argv[1:]
from neuralset.events import etypes
from neuralset import base
import neuralbench,neuraltrain
for pkg in (neuralbench,neuraltrain):
    assert r/"workspace/codex/mayo-matched-source" in Path(pkg.__file__).resolve().parents

def no_source_read(*args,**kwargs):
    raise RuntimeError('Existing P3 cache missing: refusing duplicate source preparation')
etypes.MneRaw.read=no_source_read
from pyinstrument import Profiler
from pyinstrument.renderers import SpeedscopeRenderer
profile=Profiler(interval=.005) if rep=='profile' else None
if profile:profile.start()
dest=r/'workspace/codex'/f'p3-matched-{arm}-{rep}.json'
sys.argv=[str(r/'suite_probe.py'),'eeg','p3','',str(dest)]
t=time.monotonic();cpu=time.process_time()
runpy.run_path(sys.argv[0],run_name='__main__')
if profile:
    profile.stop();renderer=SpeedscopeRenderer();renderer.processors=[]
    doc=json.loads(profile.output(renderer))
    for frame in doc['shared']['frames']:
        if frame.get('file'):frame['file']=Path(frame['file']).name
    (dest.parent/f'p3-matched-{arm}.speedscope.json').write_text(json.dumps(doc))
d=json.loads(dest.read_text());d.update(arm=arm,trial=rep,wall_s=time.monotonic()-t,cpu_s=time.process_time()-cpu,node=socket.gethostname(),peak_rss_B=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,base_sha256=hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest(),source_preparation_allowed=False)
dest.write_text(json.dumps(d,indent=2))
assert d['status']=='ok',d.get('error')
assert sum(d['counts'].values())==8000 and d['query'] is None and d['batch_limit'] is None
assert all(d['predictions'][k]['n']==v for k,v in d['counts'].items())
