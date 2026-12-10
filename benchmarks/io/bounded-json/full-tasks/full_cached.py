"""Full published P3 traversal using existing caches; refuse source signal preparation."""
import hashlib,json,os,resource,runpy,socket,sys,time
from pathlib import Path
r=Path('/voyager/ceph/groups/sdp190/bpinto/neuroai-io-20261209-xBFGoj')
device,task,arm,rep=sys.argv[1:]
reference=json.loads((r/"extended-1199145be15a/results"/f"{device}-{task}-default.json").read_text())
os.environ["NEURALBENCH_CONFIG"]=reference["site_config"]
os.environ["PROFILE_EXTRA_DATA"]=reference["source_root_override"]
assert not reference.get("config_overrides")
from neuralset.events import etypes
from neuralset import base
import neuralbench,neuraltrain
for pkg in (neuralbench,neuraltrain):
    assert r/"workspace/codex/mayo-matched-source" in Path(pkg.__file__).resolve().parents

def no_source_read(*args,**kwargs):
    raise RuntimeError('Existing native cache missing: refusing duplicate source preparation')
etypes.MneRaw.read=no_source_read
etypes.Fmri.read=no_source_read
from pyinstrument import Profiler
from pyinstrument.renderers import SpeedscopeRenderer
profile=Profiler(interval=.005) if rep=='profile' else None
if profile:profile.start()
dest=r/'workspace/codex'/f'fullcached-{device}-{task}-{arm}-{rep}.json'
sys.argv=[str(r/'suite_probe.py'),device,task,'',str(dest)]
t=time.monotonic();cpu=time.process_time()
runpy.run_path(sys.argv[0],run_name='__main__')
if profile:
    profile.stop();renderer=SpeedscopeRenderer();renderer.processors=[]
    doc=json.loads(profile.output(renderer))
    for frame in doc['shared']['frames']:
        if frame.get('file'):frame['file']=Path(frame['file']).name
    (dest.parent/f'fullcached-{device}-{task}-{arm}.speedscope.json').write_text(json.dumps(doc))
d=json.loads(dest.read_text());d.update(arm=arm,trial=rep,wall_s=time.monotonic()-t,cpu_s=time.process_time()-cpu,node=socket.gethostname(),peak_rss_B=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,base_sha256=hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest(),source_preparation_allowed=False)
dest.write_text(json.dumps(d,indent=2))
assert d['status']=='ok',d.get('error')
assert d['counts']==reference['counts'] and d['query'] is None and d['batch_limit'] is None
assert all(d['predictions'][k]['n']==v for k,v in d['counts'].items())

d["vs_prior_full"]={k:d[k]==reference[k] for k in ("counts","predictions","inputs","order")}
dest.write_text(json.dumps(d,indent=2))
