import pathlib,tarfile,struct,numpy as np,json,re,hashlib,collections
import sys
# Provide a directory containing the original two archive files (recursive search).
base=pathlib.Path(sys.argv[1])
out=[]
for name in ['ogg1_recovery_archive.tar.gz','pose_diversity_retry_results_full.tar.gz']:
 p=next(base.rglob(name));maps={};meta={};csvsteps={};blocks=collections.defaultdict(list)
 def key(n):return str(pathlib.PurePosixPath(n).parent)
 with tarfile.open(p,'r|gz') as t:
  for m in t:
   if m.isfile() and m.name.endswith('/protein.pdb'):
    ls=[l for l in t.extractfile(m).read().decode().splitlines() if l.startswith(('ATOM  ','HETATM'))]
    ca=[(i,l[21],int(l[22:26]),l[17:20].strip()) for i,l in enumerate(ls) if l[12:16].strip()=='CA']
    maps[key(m.name)]=(len(ls),ca)
   elif m.isfile() and '/extended/' in m.name and m.name.endswith('.csv'):
    csvsteps[m.name[:-4]]=[int(l.split(',')[0]) for l in t.extractfile(m).read().decode().splitlines() if l and not l.startswith('#')]
   elif m.isfile() and m.name.endswith(('/summary.json','/progress.json')):
    meta[key(m.name)]=json.load(t.extractfile(m))
 with tarfile.open(p,'r|gz') as t:
  for m in t:
   k=key(m.name)
   if not(m.isfile() and m.name.endswith('.dcd') and k in maps):continue
   b=t.extractfile(m).read();off=0
   def block():
    global off
    n=struct.unpack_from('<i',b,off)[0];off+=4
    a=b[off:off+n];off+=n
    assert struct.unpack_from('<i',b,off)[0]==n;off+=4
    return a
   h=block();assert h[:4]==b'CORD';ni=struct.unpack('<20i',h[4:84]);nframe,first,interval=ni[:3]
   block();nat=struct.unpack('<i',block())[0];n,ca=maps[k];assert nat==n
   idx=[q[0] for q in ca];frames=[];boxes=[]
   while off<len(b):
    c=block()
    assert len(c)==48;cell=struct.unpack('<6d',c);assert all(abs(cell[i])<1e-6 or abs(cell[i]-90)<1e-6 for i in (1,3,4));box=np.array([cell[0],cell[2],cell[5]]);assert np.all(box>0);boxes.append(box);c=block()
    assert len(c)==4*nat
    axes=[np.frombuffer(c,dtype='<f4')[idx]]+[np.frombuffer(block(),dtype='<f4')[idx] for _ in range(2)]
    frames.append(np.stack(axes,axis=1))
   assert len(frames)==nframe and np.isfinite(frames).all()
   
   if '/extended/' in m.name:
    seg_start,seg_end=map(int,pathlib.PurePosixPath(m.name).stem.split('_'));cs=csvsteps.get(m.name[:-4],[]);
    if len(cs)!=nframe or (len(cs)>1 and not np.all(np.diff(cs)==interval)):
     print('EXCLUDED unmatched segment',m.name,nframe,cs,flush=True);continue
    first=cs[0]
   blocks[k].append((first,interval,np.array(frames),np.array(boxes)))
 for k,bs in blocks.items():
  bs.sort(key=lambda a:a[0]);n,ca=maps[k];A=[i for i,q in enumerate(ca) if q[1]=='A'];B=[i for i,q in enumerate(ca) if q[1]=='B'];i326=[i for i in A if ca[i][2]==326];assert len(A)==345 and len(B)==140 and len(i326)==1
  xyz=np.concatenate([z for _,_,z,_ in bs]);steps=np.concatenate([a+np.arange(len(z))*b for a,b,z,_ in bs]);assert np.all(np.diff(steps)>0), (k,steps[np.where(np.diff(steps)<=0)[0]])
  boxall=np.concatenate([box for _,_,_,box in bs])
  def whole(x,box):
   y=x.copy()
   for ids in (A,B):
    delta=np.diff(y[ids],axis=0);delta-=box*np.round(delta/box);y[ids]=np.vstack([y[ids[0]],y[ids[0]]+np.cumsum(delta,axis=0)])
    assert np.max(np.linalg.norm(np.diff(y[ids],axis=0),axis=1))<6
   diff=y[B].mean(0)-y[A].mean(0);y[B]-=box*np.round(diff/box)
   return y
  ref=whole(xyz[0].astype(float),boxall[0]);occ=np.zeros((len(A),len(B)),int);series=[]
  for step,pos,box in zip(steps,xyz,boxall):
   x=pos.astype(float);delta=x[A,None,:]-x[None,B,:];raw8=int((np.sum(delta**2,axis=2)<64).sum());delta-=box*np.round(delta/box);d2=np.sum(delta**2,axis=2);occ+=d2<64;x=whole(x,box)
   pa=x[A]-x[A].mean(0);qa=ref[A]-ref[A].mean(0);u,s,v=np.linalg.svd(pa.T@qa);rot=u@np.diag([1,1,np.sign(np.linalg.det(u@v))])@v
   y=(x-x[A].mean(0))@rot+ref[A].mean(0)
   rms=lambda idx:float(np.sqrt(np.mean(np.sum((y[idx]-ref[idx])**2,axis=1))))
   series.append([int(step),round(float(step)*.002,4),int((d2<36).sum()),int((d2<64).sum()),int((d2<100).sum()),round(float(np.sqrt(d2[A.index(i326[0])].min())),4),round(rms(A),4),round(rms(B),4),raw8])
  m=meta.get(k,{})
  pairmap=[[ca[A[a]][2],ca[B[b]][2],round(float(occ[a,b]/len(xyz)),4)] for a,b in np.argwhere(occ/len(xyz)>=.05)]
  row={'run':pathlib.PurePosixPath(k).name,'archive':name,'chunks':len(bs),'frames':len(xyz),'atoms':n,'residue326':ca[i326[0]][3],'duration_ps_archived':m.get('production_ps',m.get('total_ns',0)*1000),'step_first':int(steps[0]),'step_last':int(steps[-1]),'mean_contacts_8A':round(float(np.mean([r[3] for r in series])),4),'mean_res326_dist_A':round(float(np.mean([r[5] for r in series])),4),'series':series,'occupancy_pairs_8A_ge5pct':pairmap}
  out.append(row);print(row['run'],len(bs),len(xyz),row['step_first'],row['step_last'],row['mean_contacts_8A'],flush=True)
result={'schema':1,'description':'Independent remeasurement of deposited protein DCDs; Contacts and A326 distance use orthogonal periodic minimum-image pair separations; raw un-imaged 8 A counts retained as a diagnostic. RMSD uses sequential CA minimum-image unwrapping of each chain, nearest centroid image placement of chain B, then OGG1 chain-A fit to first sampled frame. Chain B RMSD may be image-choice sensitive if unbound. Residue sequence and atom mapping verified against corresponding protein PDB. Time is integrator step × 0.002 ps, not production-relative; long-run DCD segment headers reset to local steps; use matching state CSV timestamps and preserve gaps. Frames serial, not independent.','series_columns':['step','integrator_time_ps','contacts_6A','contacts_8A','contacts_10A','nearest_BRCT_CA_from_A326_A','OGG1_CA_RMSD_A','BRCT_CA_RMSD_after_OGG1_fit_A','raw_unimaged_contacts_8A'],'runs':out}
pathlib.Path('ogg1-gcp-dynamics.json').write_text(json.dumps(result,separators=(',',':')))
print('TOTAL',len(out),sum(r['chunks'] for r in out),sum(r['frames'] for r in out))
