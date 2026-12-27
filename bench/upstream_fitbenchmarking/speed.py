# Fresh-start timing: each solver is set up again before every timed run; fastest of 5.
import json,glob,collections,numpy as np,math
rows=collections.defaultdict(dict)
for f in glob.glob('timing/*/checkpoint.json'):
    s=f.split('/')[1].rsplit('__',1)[0]
    try: blocks=json.load(open(f)).values()
    except ValueError: continue
    for b in blocks:
        for r in b['results']: rows[(s,r['name'])][r['software']+'/'+r['minimizer']]=r
fin=lambda r: bool(r) and r['accuracy'] is not None and math.isfinite(float(r['accuracy']))
U='symbfitrs/symbfitrs-default'
sup={k for k,v in rows.items() if fin(v.get(U))}
best={k:min(float(r['accuracy']) for r in rows[k].values() if fin(r)) for k in sup}
ok=lambda k,s: fin(rows[k].get(s)) and float(rows[k][s]['accuracy'])<=best[k]*(1+1e-4)+1e-12
t=lambda k,s: min(rows[k][s]['runtimes'])
group=lambda k: k[0].split('__')[0].replace('Mantid_System_Test_Data','spectra')
print('fits',len(sup))
for u in [U,'symbfitrs/symbfitrs-converge']:
    print('##',u,'solved',sum(ok(k,u) for k in sup))
    for s in sorted({s for v in rows.values() for s in v if not s.startswith('symbfitrs')}):
        both=[k for k in sup if ok(k,u) and ok(k,s)]
        q=np.array([t(k,s)/t(k,u) for k in both])
        by=collections.defaultdict(list)
        for k,x in zip(both,q): by[group(k)].append(x)
        print('%-36s solved %3d  median %6.1fx  faster %3d/%3d '%(s,sum(ok(k,s) for k in sup),np.median(q),(q>1).sum(),len(q))+' '.join(f'{g}:{np.median(v):.2f}({sum(x>1 for x in v)}/{len(v)})' for g,v in sorted(by.items())))
print('## unsolved in this pass')
for k in sorted(sup):
    if not ok(k,U): print(k[0][:60], k[1][:40], rows[k][U]['accuracy'], best[k], min((s for s in rows[k] if fin(rows[k][s])),key=lambda s: float(rows[k][s]['accuracy'])))
print('not run', sorted(set(rows)-sup))
