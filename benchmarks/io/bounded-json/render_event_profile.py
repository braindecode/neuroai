"""Render an evented Speedscope profile as an SVG timeline flamegraph."""
import hashlib,html,json,sys
from pathlib import Path
source,target=map(Path,sys.argv[1:]);doc=json.loads(source.read_text());p=doc['profiles'][0]
assert p['type']=='evented' and p['unit']=='seconds'
stack=[];spans=[]
for event in p['events']:
    if event['type']=='O':stack.append((event['frame'],event['at']))
    else:
        frame,start=stack.pop();assert frame==event['frame']
        spans.append((len(stack),start,event['at'],frame))
assert not stack
span=p['endValue']-p['startValue'];width=1200;height=60+18*(1+max(x[0] for x in spans))
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">', '<rect width="100%" height="100%" fill="white"/>',f'<text x="8" y="20" font-family="sans-serif" font-size="14">{html.escape(source.stem)} — {span:.3f} seconds (CPU process, wall-clock samples)</text>']
for depth,start,end,frame in spans:
    x=width*(start-p['startValue'])/span;w=width*(end-start)/span
    if w<.15:continue
    name=doc['shared']['frames'][frame]['name'];h=hashlib.sha256(name.encode()).digest();color=f'rgb(245,{130+h[0]%100},{70+h[1]%100})';y=40+depth*18
    svg.append(f'<g><title>{html.escape(name)}: {end-start:.6f} s</title><rect x="{x:.3f}" y="{y}" width="{w:.3f}" height="17" fill="{color}"/>')
    if w>40:svg.append(f'<text x="{x+2:.3f}" y="{y+12}" font-family="monospace" font-size="10">{html.escape(name[:int(w/6)-1])}</text>')
    svg.append('</g>')
svg.append('</svg>');target.write_text('\n'.join(svg))
