"""Independent driven Maxwell ODE references. NumPy/SciPy, cm and cm^-1.

State (Ex,Z0Hy,Ey,-Z0Hx), exp(i beta x-i omega t). Exterior incoming
TE has Ey=1 and TM has Z0Hy=1. Coupled core projected-reference fields
have half this incident amplitude at these isotropic ports. S is unchanged.
"""
import json
import numpy as np
from scipy.integrate import solve_ivp, quad_vec


def rotation():
    x,z = 0.45,0.3
    rx = np.array([[1,0,0],[0,np.cos(x),-np.sin(x)],[0,np.sin(x),np.cos(x)]])
    rz = np.array([[np.cos(z),-np.sin(z),0],[np.sin(z),np.cos(z),0],[0,0,1]])
    return rz@rx


def port(k,b,epsilon,direction):
    q = direction*np.sqrt(epsilon*k*k-b*b+0j)
    return np.array([[0,q/(k*epsilon)],[0,1],[1,0],[q/k,0]],complex)


class Reference:
    def __init__(self, loss=0., k=2.7, beta=0.7, width=0.6, principal=5., wrong_rotation=False, tolerance=2e-12):
        self.k,self.beta,self.width = k,beta,width
        r=rotation()
        if wrong_rotation:
            r=r.T
        self.epsilon = r@np.diag([4+0.2j*loss,principal+0.3j*loss,6+0.4j*loss])@r.T
        self.mu = r@np.diag([1.1+0.01j*loss,0.9+0.02j*loss,1.2+0.03j*loss])@r.T
        self.el,self.er = 1.,2.25
        def rhs(_,flat):
            states=flat.reshape(4,4)
            columns=[]
            for psi in states.T:
                e,h=self.fields(psi)
                d,b=self.epsilon@e,self.mu@h
                columns.append(1j*np.array([self.beta*e[2]+self.k*b[1], self.k*d[0],
                                            -self.k*b[0],self.k*d[1]-self.beta*h[2]]))
            return np.column_stack(columns).ravel()
        self.ode=solve_ivp(rhs,(0,width),np.eye(4,dtype=complex).ravel(),method='DOP853',
                           rtol=tolerance,atol=tolerance/100,dense_output=True)
        assert self.ode.success
        self.li,self.lo = port(k,beta,self.el,1),port(k,beta,self.el,-1)
        self.ri,self.ro = port(k,beta,self.er,-1),port(k,beta,self.er,1)
        flow=self.flow(width)
        system=np.column_stack([flow@self.lo,-self.ro])
        self.s=np.linalg.solve(system,np.column_stack([-flow@self.li,self.ri]))
        self.start=self.lo@self.s[:2,:]+np.column_stack([self.li,np.zeros((4,2))])
        self.finish=self.ro@self.s[2:,:]+np.column_stack([np.zeros((4,2)),self.ri])
        self.weights=np.array([np.sqrt(self.el*k*k-beta*beta)/(2*k),
                               np.sqrt(self.el*k*k-beta*beta)/(2*k*self.el),
                               np.sqrt(self.er*k*k-beta*beta)/(2*k),
                               np.sqrt(self.er*k*k-beta*beta)/(2*k*self.er)])
        self.normalised=self.s*np.sqrt(self.weights[:,None]/self.weights[None,:])

    def fields(self,psi):
        ex,hy,ey,mhx=psi
        e=np.array([ex,ey,0j]);h=np.array([-mhx,hy,0j])
        e[2]=(-self.beta*hy/self.k-(self.epsilon@e)[2])/self.epsilon[2,2]
        h[2]=(self.beta*ey/self.k-(self.mu@h)[2])/self.mu[2,2]
        return e,h

    def flow(self,z):
        return self.ode.sol(z).reshape(4,4)

    def field_matrix(self,z=0.17):
        return np.column_stack([np.concatenate(self.fields(psi)) for psi in (self.flow(z)@self.start).T])

    def dissipation(self):
        def density(z):
            result=[]
            for psi in (self.flow(z)@self.start).T:
                e,h=self.fields(psi)
                result.append(self.k/2*np.imag(e.conj()@self.epsilon@e+h.conj()@self.mu@h))
            return np.array(result)
        integral,error=quad_vec(density,0,self.width,epsabs=2e-11,epsrel=2e-11)
        assert error<1e-8
        return integral/self.weights


def fresnel(k=2.7,beta=0.7,width=0.6,epsilon=4.,loss=0.):
    result=[]
    e=epsilon+1j*loss
    q=[np.sqrt(v*k*k-beta*beta+0j) for v in [1.,e,2.25]]
    for tm in [False,True]:
        y=np.array(q)/([1.,e,2.25] if tm else 1.)
        a,b=(y[0]-y[1])/(y[0]+y[1]),(y[1]-y[2])/(y[1]+y[2])
        phase=np.exp(1j*q[1]*width)
        den=1+a*b*phase*phase
        result.append([(a+b*phase*phase)/den,(1+a)*(1+b)*phase/den])
    return np.array(result)


def validate():
    records=[]
    for loss,beta in [(0.,0.7),(0.,-0.7),(1.,0.7)]:
        ref=Reference(loss=loss,beta=beta)
        balance=1-np.sum(abs(ref.normalised)**2,axis=0)
        absorbed=ref.dissipation()
        continuity=np.linalg.norm(ref.flow(ref.width)@ref.start-ref.finish)
        assert continuity<1e-9
        assert max(abs(balance-absorbed))<1e-9
        if loss==0:
            assert np.linalg.norm(ref.normalised.conj().T@ref.normalised-np.eye(4))<1e-9
        else:
            assert min(balance)>0.01
        records.append({'loss':loss,'beta':beta,'s_real':ref.s.real.tolist(),'s_imag':ref.s.imag.tolist(),
                        'fields_real':ref.field_matrix().real.tolist(),'fields_imag':ref.field_matrix().imag.tolist(),
                        'absorptance':absorbed.tolist(),'continuity_error':continuity,
                        'flux_balance_error':float(max(abs(balance-absorbed)))})
    plus,minus=Reference(),Reference(beta=-0.7)
    parity=np.diag([1.,-1.,1.,-1.])
    reciprocal=np.linalg.norm(plus.normalised-parity@minus.normalised.T@parity)
    assert reciprocal<1e-9,reciprocal
    wrong_parity=np.linalg.norm(plus.normalised-minus.normalised.T)
    wrong_beta=np.linalg.norm(plus.normalised-parity@plus.normalised.T@parity)
    wrong_rotation=np.linalg.norm(plus.s-Reference(wrong_rotation=True).s)
    assert min(wrong_parity,wrong_beta,wrong_rotation)>1e-3
    # Wrong outgoing sheet replaces a passive interface by a non-passive one.
    ql,qr=np.sqrt(2.7**2-0.7**2),np.sqrt(2.25*2.7**2-0.7**2)
    wrong_sheet_reflection=(ql+qr)/(ql-qr)
    assert abs(wrong_sheet_reflection)>1
    derivatives=[]
    for name in ['k','beta','width','principal']:
        steps=[]
        for h in [1e-3,3e-4,1e-4,3e-5]:
            base={'k':2.7,'beta':0.7,'width':0.6,'principal':5.}
            a=Reference(**(base|{name:base[name]+h}));b=Reference(**(base|{name:base[name]-h}))
            steps.append(((a.s-b.s)/(2*h),(a.field_matrix()-b.field_matrix())/(2*h)))
        s,f=[(a*1e-8-b*9e-10)/(1e-8-9e-10) for a,b in zip(steps[-1],steps[-2])]
        errors=[np.linalg.norm(v[0]-s) for v in steps]
        assert errors[-1]<errors[0]/30 or max(errors)<1e-7
        derivatives.append({'name':name,'s_real':s.real.tolist(),'s_imag':s.imag.tolist(),
                            'fields_real':f.real.tolist(),'fields_imag':f.imag.tolist(),'step_errors':errors})
    scalar=fresnel()
    phases=np.exp(2j*np.pi*np.arange(32)/32)
    scalar_rate=sum(fresnel(k=2.7+1e-4*t)/t for t in phases)/(32e-4)
    thick=[]
    for width in [0.6,10.,100.,1000.]:
        values=fresnel(width=width,loss=0.4)
        assert np.isfinite(values).all()
        thick.append({'width':width,'r_real':values[:,0].real.tolist(),'r_imag':values[:,0].imag.tolist(),
                      't_real':values[:,1].real.tolist(),'t_imag':values[:,1].imag.tolist()})
    ode_convergence=[]
    for tolerance in [1e-9,2e-12,2e-13]:
        trial=Reference(tolerance=tolerance)
        s_error=np.linalg.norm(trial.s-plus.s)
        field_error=np.linalg.norm(trial.field_matrix()-plus.field_matrix())
        assert max(s_error,field_error)<2e-8
        ode_convergence.append({'tolerance':tolerance,'s_error':s_error,'field_error':field_error})
    return {'ode_convergence':ode_convergence,'convention':'cm, cm^-1; psi=(Ex,Z0Hy,Ey,-Z0Hx); exp(i beta x-i omega t)',
            'reciprocity_error':reciprocal,'negative_controls':{'wrong_parity':wrong_parity,'same_beta':wrong_beta,
                'wrong_rotation':wrong_rotation,'wrong_sheet_reflection':float(abs(wrong_sheet_reflection))},
            'records':records,'derivatives':derivatives,'scalar_real':scalar.real.tolist(),'scalar_imag':scalar.imag.tolist(),
            'scalar_rate_real':scalar_rate.real.tolist(),'scalar_rate_imag':scalar_rate.imag.tolist(),'thick':thick}


def rust(results):
    def c(r,i):return f'C::new({r:.17e},{i:.17e})'
    def vector(real,imag):return '['+','.join(c(a,b) for a,b in zip(real,imag))+']'
    def matrix(real,imag):return '['+','.join(vector(a,b) for a,b in zip(real,imag))+']'
    lines=['// Generated by maxwell_reference.py --rust. Independent ODE values.','const REFERENCE: [ConformanceReference;3] = [']
    for r in results['records']:
        lines+=['ConformanceReference {',f'loss: {r["loss"]:.1f}, beta: {r["beta"]},',
                's: '+matrix(r['s_real'],r['s_imag'])+',','fields: '+matrix(r['fields_real'],r['fields_imag'])+',',
                'absorptance: '+repr(r['absorptance'])+',','},']
    lines+= ['];','const DERIVATIVES: [DerivativeReference;4] = [']
    for r in results['derivatives']:
        lines+=['DerivativeReference {',f'name: "{r["name"]}",','s: '+matrix(r['s_real'],r['s_imag'])+',',
                'fields: '+matrix(r['fields_real'],r['fields_imag'])+',','},']
    lines+= ['];','const SCALAR: [[C;2];2] = '+matrix(results['scalar_real'],results['scalar_imag'])+';',
             'const SCALAR_RATE: [[C;2];2] = '+matrix(results['scalar_rate_real'],results['scalar_rate_imag'])+';',
             'const THICK: [(f64, [[C;2];2]);4] = [']
    for r in results['thick']:
        values=[[r['r_real'][i],r['t_real'][i]] for i in range(2)]
        imag=[[r['r_imag'][i],r['t_imag'][i]] for i in range(2)]
        lines += [f'({r["width"]:.1f},'+matrix(values,imag)+'),']
    return '\n'.join(lines+['];',''])


if __name__=='__main__':
    import sys
    results=validate()
    print(rust(results) if '--rust' in sys.argv else json.dumps(results,indent=2))
