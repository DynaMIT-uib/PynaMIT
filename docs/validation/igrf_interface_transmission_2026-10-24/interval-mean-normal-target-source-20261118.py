from pathlib import Path
import hashlib,json,sys
import numpy as np
from kompe import SHBasis
from scripts.tools.observe_coupled_fields import read_arrays,load_tube_geometry,igrf_snapshot
from scripts.tools.observe_coupled_surface_induction import mean_sources
from scripts.tools.observe_coupled_faraday import boundary_curl_moments
from scripts.tools.observe_ribbon_normal_lift import normal_flux_moments
base=Path(sys.argv[1]);prov={}
def dig(p):
    with p.open('rb') as f:prov[str(p)]=hashlib.file_digest(f,'sha256').hexdigest()
    return prov[str(p)]
def meta(p):dig(p);return json.loads(p.read_text())
m,mp=read_arrays(base/'coupled-solid-potential-ribbon-moments-L256-20261118.npz',prov)
basis=SHBasis(256,256,legendre_method='scipy');ell=np.asarray(basis.n)
np.testing.assert_array_equal(ell,m['degrees']);np.testing.assert_array_equal(basis.m,m['orders'])
lift=normal_flux_moments(ell,m['rule_192'][:,0]); paths=mp['paths']
batches={}; histories=[]; checks=[]; controls=[]; fields=None; payload=dict(degrees=ell,orders=np.asarray(basis.m))
for ds,n in [('equilibrated-step-20261117',32),('refined-mass-step-20261118',24)]:
    p=base/('coupled-'+ds+'.parts')/f'trajectory-{n:03d}.npz'
    saved,tr=read_arrays(p,prov);gp=Path(tr['geometry'])
    assert dig(gp)==mp['geometry_sha256']==tr['provenance'][str(gp)]
    if fields is None: G=load_tube_geometry(gp);fields=igrf_snapshot();opts=tr['options']; units=tr['units']
    assert tr['options']==opts and tr['units']==units
    t=saved['times'];dt=np.diff(t); np.testing.assert_array_equal(t,[0,.5,5,20])
    mn,rep,src=mean_sources(p,saved,tr,G,fields,prov)
    for side in ('lower','upper'):
        for suffix in ('source','scalar','scalar_rate'):
            key=side+'_'+suffix;batches.setdefault(key,[]).append(mn[key][...,1:])
    histories.append(dict(n=n,trajectory_sha256=tr['sha256'],mass_degree=tr['controls']['energy']['poloidal']['degree'],source_replay=src,trajectory_replay=rep.tolist()))
    controls += [tr['controls']['drive_scale']]*len(dt)
    del saved,mn
native={k:np.concatenate(v,axis=-1) for k,v in batches.items()};native['times']=np.arange(len(controls));del batches
gam=np.asarray(controls);allint=np.tile(dt,len(histories));R0=units['reference_radius_m']
for q,nv in [(8,640),(12,768)]:
    curl=units['magnetic_scale_T']*np.stack([boundary_curl_moments(native,opts,G,basis,upper=s,field=fields,drive_scale=gam,order=q,longitudes=nv,method='ducc') for s in (False,True)])*allint
    payload[f'integrated_surface_curl_q{q}_T']=curl
    predicted={}
    for l in (13,48,80,128,192,224,256):
        k=ell<=l
        predicted[str(l)]=(-R0**2*np.einsum('rsk,skf->rf',lift[:,:,k],curl[:,k])).tolist()
    checks.append(dict(rule=[q,nv],endpoint_potential_flux_from_minus_curl_Wb=predicted))
    print('Completed independent two-boundary time-integrated electric target',q,nv,flush=True)
binary=base/'coupled-mean-electric-normal-flux-target-on-ribbons-n032-n024-20261118.npz'
with binary.open('xb') as f:np.savez_compressed(f,**payload)
for fn in (mean_sources,normal_flux_moments,boundary_curl_moments):dig(Path(fn.__code__.co_filename))
out=dict(scope="Independent target for the harmonic, normal-field part of the gap magnetic flux change. Surface Faraday requires Delta Br = -integral curl_S E dt on both spheres. Integrate the physical weak curl on actual analytic interval-mean states; no magnetic field, current rate, or ribbon voltage is used to determine these harmonic targets. They do not by themselves give the zero-normal part of the field or prove dynamic consistency.",geometry_sha256=mp['geometry_sha256'],cases=histories,paths=paths,times_s=t.tolist(),columns='Three intervals of original n32, then the same intervals of finer n24',rules=checks,binary=binary.name,sha256=dig(binary),source_sha256=prov,full_model_accepted=False)
out['executed_source']=Path(__file__).read_text()
with binary.with_suffix('.json').open('x') as f:
    json.dump(out,f,indent=1,allow_nan=False)
    f.write('\n')
