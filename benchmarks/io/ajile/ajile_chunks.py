"""Measure HDF5's POSIX read traffic and source compressed chunk geometry across 8 native recordings."""
import hashlib,json,sys,time
from collections import Counter
from pathlib import Path
import h5py,numpy as np
from neuralfetch.studies.peterson2022ajile12 import Peterson2022Ajile12
r=Path(__file__).resolve().parents[1];d=r/'cold-1210';arm,rep=sys.argv[1:];study=Peterson2022Ajile12(path=r/'extra-data');ts=list(study.iter_timelines());indices=json.loads((d/'ajile-event-selection.json').read_text());metrics=[]

def counters():return {k:int(v) for k,v in (z.split(': ') for z in Path('/proc/self/io').read_text().splitlines())}
for i in indices:
    with h5py.File(study._nwb_path(ts[i])) as f:
        series=f['acquisition/ElectricalSeries'];signal=series['data'];on=f['intervals/reaches/start_time'][:];rate=float(series['starting_time'].attrs['rate']);n=signal.shape[0];margin=int(rate*2);s=on*rate;c=s.astype(int);lo=np.clip(c-margin,0,n);hi=np.clip(c+margin,0,n);out=s+margin<n;height,width=signal.chunks;assert width==1;rdcc=signal.id.get_access_plist().get_chunk_cache()
        t=time.monotonic();a=counters();touched=Counter()
        if arm=='before':
            gap=np.isnan(signal[:,0]);blanks=np.concatenate([[0],np.cumsum(gap)]);out &= blanks[hi]==blanks[lo];touched.update(range((n+height-1)//height));source_B=n*signal.dtype.itemsize
        else:
            source_B=0
            for ix in np.flatnonzero(out):
                start,stop=sorted((lo[ix],hi[ix]));source_B+=int(stop-start)*signal.dtype.itemsize
                out[ix]=not np.isnan(signal[start:stop,0]).any()
                if stop>start:touched.update(range(start//height,(stop-1)//height+1))
        b=counters();elapsed=time.monotonic()-t
        volumes={j:signal.id.get_chunk_info_by_coord((int(j)*height,0)).size for j in touched};metrics.append(dict(index=i,timeline_n=n,physical_shape=[height,width],raw_chunk_cache_bytes=rdcc[1],disk_unique_chunk_B=sum(volumes.values()),disk_no_reuse_chunk_B=sum(volumes[j]*n for j,n in touched.items()),intersections=sum(touched.values()),unique=len(touched),read_B=source_B,elapsed_s=elapsed,retained=int(out.sum()),digest=hashlib.sha256(out.tobytes()).hexdigest(),linux_io={k:b[k]-a[k] for k in b}))
(d/f'ajile-chunks-{arm}-{rep}.json').write_text(json.dumps(dict(mode=arm,rep=rep,metrics=metrics),indent=2))
