from pathlib import Path
import hashlib,json,sys,zipfile
import numpy as np
from scripts.tools.observe_coupled_fields import read_arrays
from scripts.tools.observe_ribbon_normal_lift import normal_flux_moments
base=Path(sys.argv[1]); prov={}
def dig(p):
    with p.open('rb') as f:prov[str(p)]=hashlib.file_digest(f,'sha256').hexdigest()
    return prov[str(p)]
def meta(n):
    p=base/n;dig(p);return json.loads(p.read_text())
p=base/'coupled-mean-electric-normal-flux-target-on-ribbons-n032-n024-20261118.npz'
with zipfile.ZipFile(p) as archive:assert archive.testzip() is None
binary_sha=dig(p)
with np.load(p) as z: E={k:z[k] for k in z.files}
mom,mp=read_arrays(base/'coupled-solid-potential-ribbon-moments-L256-20261118.npz',prov)
ell,orders=E['degrees'],E['orders']
for k in ['degrees','orders']:np.testing.assert_array_equal(E[k],mom[k])
paths=mp['paths']; ghash=mp['geometry_sha256']; bands=(13,48,80,128,192,224,256)
lift=normal_flux_moments(ell,mom['rule_192'][:,0])
spec=[('original',32,'equilibrated-step-20261117','n016-n020-n032','n032'),('refined',24,'refined-mass-step-20261118','n024','finer-n024')]
total=meta('coupled-total-reference-response-native-ribbon-scales-20261118.json')
fine=meta('coupled-finer-n024-complete-ribbon-faraday-and-crossed-convergence-20261118.json')
arrs=[];cases=[]
for j,(which,n,d,interval,cur) in enumerate(spec):
    tr=meta('coupled-'+d+f'.parts/trajectory-{n:03d}.json');sha=tr['sha256']
    gh=Path(tr['geometry']);assert tr['provenance'][str(gh)]==ghash==dig(gh)
    ref,rr=read_arrays(base/f'coupled-endpoint-interval-convergence-{interval}-20261118.npz',prov)
    i,=[i for i,case in enumerate(rr['cases']) if case['trajectory_sha256']==sha]
    time=rr['times_s'];dt=np.diff(time); assert time==[0,.5,5,20] and paths==rr['paths']==total['paths']==fine['paths']
    np.testing.assert_array_equal(ref['degrees'],ell[ell<=80]);np.testing.assert_array_equal(ref['orders'],orders[ell<=80])
    replay=rr['cases'][i];sc=slice(3*j,3*j+3);r0=tr['units']['reference_radius_m']
    c8,c12=[E[f'integrated_surface_curl_q{q}_T'][...,sc] for q in (8,12)]
    assert c12.shape==(2,len(ell),3) and c8.shape==c12.shape
    low_error=[]
    for q,higher in [(8,c8),(12,c12)]:
        delta=higher[:,ell<=80]-ref[f'integrated_curl_q{q}_T'][...,3*i:3*i+3]
        low_error.append(np.max(abs(delta),axis=1).tolist())
        np.testing.assert_allclose(delta,0,atol=1e-18,rtol=0)
    direct=meta(f'coupled-current-only-zero-normal-ribbon-source-{cur}-20261118.json')
    assert ghash==direct['geometry_sha256'] and paths==direct['paths'] and sha==direct['trajectory_sha256'] and time==direct['times_s']
    if which=='original':
        row,=[r for r in total['rows'] if r['trajectory_sha256']==sha]
        e=np.asarray(row['response_electric'])[:,4:]+np.asarray(row['steady_voltage_V'])[:,None]*dt
        rules=[]
        for q in (8,16):
            tor=meta(f'coupled-native-toroidal-ribbon-map-forward-control-q{q:03d}-20261118.json')
            assert tor['paths']==paths
            rules.append(np.asarray(next(r['toroidal_V_then_Wb'] for r in tor['observations'] if r['trajectory_sha256']==sha))[:,4:])
        tor8,tor16=rules
    else:
        assert fine['trajectory_sha256']==sha
        e=np.asarray(fine['actual_electric'])[:,4:]
        tor=meta('coupled-ribbon-toroidal-paired-n024-20261118.json')
        assert tor['trajectory_sha256']==sha and tor['paths']==paths
        tor8,tor16=(np.asarray(next(r['refined_toroidal_V_then_Wb'] for r in tor['results'] if r['q']==q))[:,4:] for q in (8,16))
    independent_e=np.asarray(replay['ribbon_endpoint_arc_integrals_Wb']).sum(axis=1)
    np.testing.assert_allclose(independent_e,e,atol=5e-8,rtol=0)
    h_by_band={};J_by_band={};perimeter={};rows=[]
    for L in bands:
        k=ell<=L
        h8,h12=[-r0**2*np.einsum('rsk,skf->rsf',lift[:,:,k],f[:,k]) for f in (c8,c12)]
        need=-e-h12.sum(axis=1)
        pol48,pol96=[np.array(r['signed_flux_by_band'][str(L)])[:,4:] for r in direct['rules']]
        h_by_band[L]=need;J_by_band[L]=tor16+pol96
        rows.append(dict(degree=L,normal_flux_by_sphere_Wb=h12.tolist(),normal_flux_q8_q12_change_by_sphere_max_Wb=np.abs(h12-h8).max(axis=0).tolist(),required_current_flux_Wb=need.tolist(),current_error_Wb=(J_by_band[L]-need).tolist(),max_abs_matched_error_Wb=abs(J_by_band[L]-need).max(axis=0).tolist(),source_perimeter_change_max_Wb=abs(pol96-pol48).max(axis=0).tolist()))
    for k,row in zip(bands,rows,strict=True): row['max_current_error_holding_electric_target_at_256_Wb']=abs(J_by_band[k]-h_by_band[256]).max(axis=0).tolist()
    cases.append(dict(which=which,n=n,trajectory_sha256=sha,magnetic_sha256=direct['current_coefficient_archive_sha256'],electric_arc_integral_Wb=e.tolist(),arc_replay_max_Wb=float(abs(independent_e-e).max()),surface_curl_signed_low_band_replay_max_T=low_error,low_band_trajectory_replay=replay['replay'],low_band_source_replay=replay['native_source_check'],toroidal_radial_rule_change_max_Wb=abs(tor16-tor8).max(axis=0).tolist(),bands=rows))
out=dict(scope='Faraday on actual finite gap ribbons, separating the zero-normal current part from the unique harmonic field required by the electric curls on both spheres. Independent physical current coefficients and untruncated native toroidal flux use true endpoint source changes; boundary E is evaluated at the exact interval means. No rates differenced or fitted. A finite angular band is NOT a bound on native interface tails. The two histories and observables are matched; they are not the same physical trajectory.',times_s=time,paths=paths,cases=cases,normal_input_binary=p.name,normal_input_sha256=binary_sha,geometry_sha256=ghash,source_sha256=prov,flux_unit='Wb',full_model_accepted=False)
result=base/'coupled-verified-high-band-interval-current-target-n032-n024-20261118.json'
out['executed_source']=Path(__file__).read_text()
with result.open('x') as f:
    json.dump(out,f,allow_nan=False,indent=1)
    f.write('\n')
print(result,flush=True)

