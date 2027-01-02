import pathlib,hashlib,json,collections,numpy as np,shlex,sys
root=pathlib.Path(sys.argv[1])
index={r['id']:r for r in json.loads((root/'structure-index.json').read_text())}
aa=dict(zip('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL'.split(),'ARNDCQEGHILKMFPSTWYV'))
def parse(path):
 rows=[]
 if path.suffix=='.pdb':
  for l in path.read_text().splitlines():
   if l[:6] not in ('ATOM  ','HETATM'):continue
   rows.append(dict(group=l[:6].strip(),atom=l[12:16].strip(),alt=l[16].strip() or '.',res=l[17:20].strip(),chain=l[21],num=int(l[22:26]),ins=l[26].strip(),xyz=[float(l[i:i+8]) for i in [30,38,46]],occ=float(l[54:60]),elem=l[76:78].strip(),b=float(l[60:66])))
 else:
  cols=[];in_atoms=False
  for l in path.read_text().splitlines():
   if l.startswith('_atom_site.'):
    cols.append(l.strip().split('.')[1]);in_atoms=True;continue
   if in_atoms and l.startswith(('ATOM ','HETATM ')):
    a=shlex.split(l);assert len(a)==len(cols),(path,len(a),len(cols));d=dict(zip(cols,a))
    if d['pdbx_PDB_model_num']!='1':continue
    rows.append(dict(group=d['group_PDB'],atom=d['auth_atom_id'],alt=d['label_alt_id'],res=d['auth_comp_id'],chain=d['auth_asym_id'],num=int(d['auth_seq_id']),ins=d['pdbx_PDB_ins_code'],xyz=[float(d['Cartn_'+i]) for i in 'xyz'],occ=float(d['occupancy']),elem=d['type_symbol'],b=float(d['B_iso_or_equiv'])))
   elif in_atoms and l.startswith('#'):break
 return rows
specs=[('1EBM','8OG','8-oxoG lesion nucleotide','human','substrate; K249Q construct'),('10MN','A1C6R','F51','human','product-state agonist; F51 alternate B occupancy 0.81'),('6RLW','K8Q','TH5487','human','inhibitor'),('7AYY','SEQ','TH10785','human','organocatalytic switch'),('9F8U','A1IBK','TH7399','mouse','organocatalytic comparator'),('9F8Z','A1IBJ','TH13677','mouse','organocatalytic comparator'),('9HLF','A1IVU','TH14445','mouse','organocatalytic comparator')]
af=next(root.glob('structures/AF-O15527.pdb'));ar=parse(af);canonical=[{'n':a['num'],'aa':aa[a['res']],'ca':a['xyz'],'plddt':a['b']} for a in ar if a['atom']=='CA' and a['res'] in aa];assert len(canonical)==345
records=[]
for id,lig,name,species,role in specs:
 meta=index[id];path=root/'structures'/pathlib.Path(meta['file']).name;sha=hashlib.sha256(path.read_bytes()).hexdigest();assert sha==meta['sha256']
 rows=[a for a in parse(path) if a['elem'].upper() not in ('H','D') and a['occ']>0];proteins=collections.defaultdict(list);ligs=collections.defaultdict(list);dna=collections.defaultdict(list);product=collections.defaultdict(list)
 for a in rows:
  if a['res'] in aa and a['group']=='ATOM':proteins[a['chain']].append(a)
  elif a['res']==lig:ligs[(a['chain'],a['num'],a['alt'])].append(a)
  elif a['res'] in ['DA','DC','DG','DT','DI','8OG','A1C6T','A1C6S']:dna[a['chain']].append(a)
 for (lc,ln,alt),la in ligs.items():
  if not la:continue
  lxyz=np.array([a['xyz'] for a in la])
  nearest=[]
  for chain,pa in proteins.items():
   pxyz=np.array([a['xyz'] for a in pa]);D=np.sum((pxyz[:,None]-lxyz[None,:])**2,axis=2);nearest.append((float(D.min()),chain))
  chain=min(nearest)[1]
  # Protein conformer: use shared altlocs and matching ligand label only when alternate identity exists, otherwise highest occupancy per atom.
  byatom={}
  for a in proteins[chain]:
   k=(a['num'],a['ins'],a['atom'])
   priority=(a['alt'] in ('.','?',' '),a['alt']==alt,a['occ'])
   if k not in byatom or priority>byatom[k][0]:byatom[k]=(priority,a)
  pa=[a for _,a in byatom.values()];res=collections.defaultdict(list)
  for a in pa:res[a['num']].append(a)
  rlist=[]
  for n,atoms in sorted(res.items()):
   D=np.linalg.norm(np.array([a['xyz'] for a in atoms])[:,None]-lxyz[None,:],axis=2);i,j=np.unravel_index(D.argmin(),D.shape)
   ca=next((a['xyz'] for a in atoms if a['atom']=='CA'),None)
   if ca is None:continue
   a,b=atoms[i],la[j]
   row={'n':n,'aa':aa[a['res']],'ca':ca,'d':round(float(D[i,j]),3),'pa':a['atom'],'la':b['atom']}
   if id=='1EBM':
    base=[i for i,l in enumerate(la) if "'" not in l['atom'] and l['elem']!='P' and not l['atom'].startswith('OP')]
    row['base_d']=round(float(D[:,base].min()),3)
   rlist.append(row)
  # Preserve DNA including lesion for orientation, only actual deposited atoms; avoid alternate product conformations overlay by default.
  dnarows=[]
  if id in ('1EBM','10MN'):
   for dc,atoms in dna.items():
    for a in atoms:
     if a['atom'] in ('P',"C1'","C4'") or a['res'] in ('A1C6T','A1C6S'):
      dnarows.append({'chain':dc,'n':a['num'],'res':a['res'],'atom':a['atom'],'alt':a['alt'],'xyz':a['xyz']})
  # separate any DNA context neighbors: exact min over ordinary DNA heavy atoms (exclude selected 8OG ligand)
  dn=[a for atoms in dna.values() for a in atoms if a['res'] not in ('A1C6T','A1C6S','8OG')]
  if dn:
   dx=np.array([a['xyz'] for a in dn])
   for row in rlist:
    a=res[row['n']];D=np.linalg.norm(np.array([x['xyz'] for x in a])[:,None]-dx[None,:],axis=2)
    row['dna_d']=round(float(D.min()),3)
  records.append({'id':id,'name':name,'ligand_code':lig,'role':role,'species':species,'protein_chain':chain,'ligand_chain':lc,'ligand_number':ln,'ligand_alt':alt,'ligand_occupancy':[min(a['occ'] for a in la),max(a['occ'] for a in la)],'ligand_atoms':[{'atom':a['atom'],'elem':a['elem'],'xyz':a['xyz']} for a in la],'residues':rlist,'dna_context':dnarows,'sha256':sha,'source':meta['source']})
  print(id,chain,lc,ln,alt,len(la),len(rlist),sum(x['d']<=4 for x in rlist),[(x['n'],x['aa'],x['d']) for x in sorted(rlist,key=lambda x:x['d'])[:5]])
# compare numbering against AF human (do not assert mouse equivalence from identity)
for r in records:
 lookup={x['n']:x['aa'] for x in canonical}
 r['same_number_identical']=sum(lookup.get(x['n'])==x['aa'] for x in r['residues'])
 r['same_number_comparable']=sum(x['n'] in lookup for x in r['residues'])
data={'schema':1,'method':'Coordinate-derived minimum heavy atom distance in Å, deposited asymmetric unit, nearest protein chain per ligand instance; no crystallographic symmetry mates, waters or energy estimates. Alternate locations: shared or matching ligand label, else highest occupancy per protein atom; selected F51 alt B explicitly shown. 1EBM base-only distances exclude sugar/phosphate atoms; DNA distances separate other DNA atoms. Mouse numbering remains deposited, not asserted equivalent to human; same-number identity reported as QC. Missing residues absent, not zero contact.','reference':canonical,'structures':records}
pathlib.Path('residue-ligand-map.json').write_text(json.dumps(data,separators=(',',':')))
print('copies',len(records),'residue records',sum(len(r['residues']) for r in records))
