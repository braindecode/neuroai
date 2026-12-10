"""Measure I/O and wall time after evicting only our isolated node-local copy of native NWB files."""
import ctypes,hashlib,json,mmap,os,resource,shutil,sys,time
from pathlib import Path
import pandas as pd
from neuralfetch.studies.peterson2022ajile12 import Peterson2022Ajile12
r=Path(__file__).resolve().parents[1];q=r/'cold-1210';root=Path('/tmp/nb-ajile-cold');root.mkdir(exist_ok=True);idx=int(sys.argv[1]);arm,rep=sys.argv[2:]
remote=Peterson2022Ajile12(path=r/'extra-data')
tl=list(remote.iter_timelines())[idx];src=remote._nwb_path(tl)
study=Peterson2022Ajile12(path=root);dst=study.path/'download'/study.DANDISET_ID/src.parent.name/src.name
manifest=json.loads((q/'ajile-sha256.json').read_text());meta=next(d for d in manifest if d.get('path')=='/'.join(src.parts[-2:]));assert src.stat().st_size==meta['size']
def pages(fd,n):
    q=mmap.PAGESIZE;length=(n+q-1)//q
    with mmap.mmap(fd,n,flags=mmap.MAP_PRIVATE,prot=mmap.PROT_READ|mmap.PROT_WRITE) as mm:
        buf=(ctypes.c_char*1).from_buffer(mm);vec=ctypes.create_string_buffer(length)
        f=ctypes.CDLL(None,use_errno=True).mincore;f.argtypes=(ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p)
        assert f(ctypes.addressof(buf),n,ctypes.addressof(vec))==0
        del buf;return sum(z&1 for z in vec.raw)*q
def os_io():return {k:int(v) for k,v in (line.split(': ') for line in Path('/proc/self/io').read_text().splitlines())}
if arm=='stage':
    dst.parent.mkdir(exist_ok=True,parents=True)
    atlas=study.path/'download/fsaverage_aparc+aseg.mgz';atlas_src=remote.path/'download/fsaverage_aparc+aseg.mgz'
    if not atlas.exists():shutil.copyfile(atlas_src,atlas)
    start=time.monotonic();shutil.copyfile(src,dst)
    with dst.open('rb') as f:os.fsync(f.fileno())
    assert dst.stat().st_size==src.stat().st_size
    (q/f'ajile-device-{idx}-stage.json').write_text(json.dumps(dict(index=idx,bytes=dst.stat().st_size,stage_s=time.monotonic()-start)));sys.exit(0)
if arm=='done':
    assert root in dst.parents;dst.unlink();sys.exit(0)
assert dst.stat().st_size==meta['size']
with dst.open('rb') as f:
    n=dst.stat().st_size;os.posix_fadvise(f.fileno(),0,n,os.POSIX_FADV_DONTNEED);resident=pages(f.fileno(),n)
assert resident < n*.01,(resident,n)
a=os_io();start=time.monotonic();df=study._load_one(tl);elapsed=time.monotonic()-start;b=os_io()
with dst.open('rb') as f:cached_after=pages(f.fileno(),n)
h=hashlib.sha256(pd.util.hash_pandas_object(df,index=True).values.tobytes());h.update(repr((df.dtypes.to_list(),df.columns.to_list(),df.attrs,type(df.index))).encode())
result=dict(index=idx,arm=arm,repeat=rep,source_bytes=n,resident_before_B=resident,resident_after_B=cached_after,seconds=elapsed,linux_io={k:b[k]-a[k] for k in b},rows=len(df),digest=h.hexdigest(),process_rss_B=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
(q/f'ajile-device-{idx}-{arm}-{rep}.json').write_text(json.dumps(result,indent=2));print(result)
