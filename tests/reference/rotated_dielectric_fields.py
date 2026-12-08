"""Independent constant-layer Maxwell matching; public Lamina API only."""
import json,time
import numpy as np
import lamina
Z0=376.730313412

def reference(eps,beta,k0,d,z,side):
    # SI Maxwell generator for psi=(Ex,Z0 Hy,Ey,-Z0 Hx), dpsi/dz=iKpsi.
    g=np.zeros((4,4),complex)
    g[0,1]=k0-beta**2/(k0*eps[2,2]);g[1,0]=k0*eps[0,0]
    g[1,2]=k0*eps[0,1];g[2,3]=k0
    g[3,0]=k0*eps[1,0];g[3,2]=k0*eps[1,1]-beta**2/k0
    roots,v=np.linalg.eig(g);iv=np.linalg.inv(v)
    propagator=lambda zz:(v*np.exp(1j*roots*zz))@iv
    ec=1.444**2;kappa=np.sqrt(complex(ec*k0**2-beta**2))
    if kappa.imag<0:kappa=-kappa
    def exterior(k):return np.array([[k/(k0*ec),0],[1,0],[0,1],[0,k/k0]],complex)
    left,right=exterior(-kappa),exterior(kappa)
    matching=np.column_stack((propagator(d)@left,-right))
    _,s,vh=np.linalg.svd(matching);coeff=vh[-1].conj()
    initial=left@coeff[:2];end=right@coeff[2:]
    out=[]
    for zz in z:
        if zz<0 or (zz==0 and side=='-z'):
            state=initial*np.exp(-1j*kappa*zz);e=ec
        elif zz>d or (zz==d and side=='+z'):
            state=end*np.exp(1j*kappa*(zz-d));e=ec
        else:state=propagator(zz)@initial;e=eps[2,2]
        ex,hy,ey,minus_hx=state
        out.append([ex,ey,-beta*hy/(k0*e),-minus_hx,hy,beta*ey/k0])
    return np.array(out),float(s[-1]/s[0])

for t in [.3e-6,.6e-6]:
 for theta in [30.,60.]:
    a=np.deg2rad(theta);r=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1.]])
    eps=r@np.diag([2.138**2,2.211**2,2.211**2])@r.T
    stack=lamina.Stack(1.444**2,[lamina.Layer(lamina.TensorMaterial(eps),t)],1.444**2)
    start=time.perf_counter();basis=lamina.enumerate_guided_modes(stack,lamina.GuidedRequest(wavelength_m=1.55e-6,family='all'),strict=True);search_s=time.perf_counter()-start
    z=np.unique(np.r_[np.linspace(-1e-6,t+1e-6,11),np.linspace(0,t,71),0.,t]);k0=2*np.pi/1.55e-6
    for i,m in enumerate(basis.modes):
        begin=time.perf_counter();e,h=basis.field_arrays(z,modes=[i]);array_s=time.perf_counter()-begin
        begin=time.perf_counter();p=basis.sample_fields(i,z);sample_s=time.perf_counter()-begin
        assert np.array_equal(e[0],p.electric_v_per_m) and np.array_equal(h[0],p.magnetic_a_per_m)
        actual=np.c_[e[0],h[0]*Z0]
        ref,margin=reference(eps,m.n_eff*k0,k0,t,z,'+z')
        gauge=np.vdot(ref,actual)/np.vdot(ref,ref)
        error=float(np.max(abs(actual-gauge*ref))/np.max(abs(actual)))
        assert error<1e-6,(t,theta,i,error)
        ep,hp=basis.field_arrays([0.,t],modes=[i],side='+z');em,hm=basis.field_arrays([0.,t],modes=[i],side='-z')
        # Tangential E and H; no equality imposed on normal E.
        tang_plus=np.c_[ep[0,:,:2],hp[0,:,:2]*Z0];tang_minus=np.c_[em[0,:,:2],hm[0,:,:2]*Z0]
        continuity=float(np.max(abs(tang_plus-tang_minus))/np.max(abs(actual)))
        assert continuity<1e-7,(t,theta,i,continuity)
        # Constitutive normal D and B, independently sampled directed traces.
        normal_error=[]
        for j in range(2):
            epsplus=eps if j==0 else np.eye(3)*1.444**2
            epsminus=np.eye(3)*1.444**2 if j==0 else eps
            normal_error.extend([(epsplus@ep[0,j])[2]-(epsminus@em[0,j])[2],(hp[0,j,2]-hm[0,j,2])*Z0])
        normal=float(max(abs(np.array(normal_error)))/np.max(abs(actual)))
        assert normal<1e-7,(t,theta,i,normal)
        print(json.dumps(dict(t=t,theta=theta,mode=i,n_eff=[m.n_eff.real,m.n_eff.imag],reference_residual=margin,field_error=error,tangential_residual=continuity,normal_residual=normal,search_s=search_s,array_s=array_s,sample_s=sample_s)),flush=True)
