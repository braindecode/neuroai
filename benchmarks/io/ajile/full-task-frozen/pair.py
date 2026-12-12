"""Verify 55 complete native AJILE12 recordings, then traverse all windows with both revisions."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

area=Path(__file__).resolve().parent
final=area.parent
root=final.parent
first=root/"extended-4d8099e"
key="ieeg-pose-Peterson2022Ajile12"
row=next(r for r in json.loads((final/"manifest.json").read_text()) if r["entry"]==key)
receipt=root/"extended-sources-1210/peterson.json"
assert json.loads(receipt.read_text())["complete_sessions"]==55
scratch=Path("/tmp/ajile-cache")
scratch.mkdir(exist_ok=True)
disk=shutil.disk_usage(scratch)
assert disk.free >= 480 * 2**30, f"Only {disk.free/2**30:.1f} GiB free in current node-local mount before preparation"
assert Path(row["source_root_override"]).is_relative_to(root)
paths={}
for label,sha in [("final","1199145be15a8f5955e59e76888741a24f9fd482"),("original","2e0dc209e02e21f269f7cdce2a74026faac4ca4a")]:
    site=json.loads((root/"config-full-after.json").read_text())
    site.update(DATA_DIR=str(root/"extra-data"),CACHE_DIR=str(scratch),SAVE_DIR="/tmp/ajile-save-"+label)
    conf=area/(label+"-site.json")
    conf.write_text(json.dumps(site))
    output=area/(label+".json")
    fork=Path("/tmp/ajile-fork")/label
    packages=[str(fork/(s+"-repo")) for s in ("neuralbench","neuralfetch","neuralset","neuraltrain","neuralreport")]
    extras=[root/"optional",root/"private-layout/wheels",root/"private-layout/language-runtime/packages"]
    controls={"data.neuro.infra.keep_in_ram":False}
    env=dict(os.environ,AJILE_LOCAL_STORE="1",EXTENDED_FORK=str(fork),EXTENDED_REVISION=sha,EXTENDED_OVERRIDES=json.dumps(controls),
             PROFILE_EXTRA_DATA=str(root/"extra-data"),PROFILE_TIMELINE_JOBS="1",NEURALBENCH_CONFIG=str(conf),
             PYTHONPATH=":".join(packages+list(map(str,extras))))
    with (area/(label+".log")).open("a") as log:
        result=subprocess.run([sys.executable,str(final/"full_probe.py"),row["device"],row["task"],row["variant"],str(output)],env=env,stdout=log,stderr=subprocess.STDOUT)
    assert result.returncode==0 and output.is_file()
    d=json.loads(output.read_text())
    d.update(entry=key,site_config=str(conf),source_root_override=str(root/"extra-data"),config_overrides=controls,
             job=os.environ["HOSTNAME"],storage="Single pod emptyDir, same cache for both arms",fork_commit=sha,
             raw_source_receipt=str(receipt),cache_initial_free_gib=disk.free/2**30)
    output.write_text(json.dumps(d,indent=2))
    assert d.get("status")=="ok",d.get("error")
    assert d["query"] is None and d["batch_limit"] is None and d["counts"] and all(d["predictions"][split]["n"]==n for split,n in d["counts"].items())
    paths[label]=output
a,b=[json.loads(paths[n].read_text()) for n in ("original","final")]
assert all(a[k]==b[k] for k in ("counts","predictions","inputs","order"))
b["vs_original"]={k:True for k in ("counts","predictions","inputs","order")}
def publish(dest,obj):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.is_file():
        previous=dest.read_text();(area/("prior-"+dest.parent.name+"-"+dest.name)).write_text(previous)
    tmp=dest.with_suffix(".ajile-published");tmp.write_text(json.dumps(obj,indent=2));tmp.replace(dest)
publish(first/"baseline"/(key+".json"),a)
publish(final/"results"/(key+".json"),b)
(area/"pair.ready").write_text(json.dumps(dict(complete_sessions=55,counts=b["counts"],matched=["inputs","order","counts","predictions"],node_cache=str(scratch))))
print("AJILE12 full pair complete",b["counts"],flush=True)
