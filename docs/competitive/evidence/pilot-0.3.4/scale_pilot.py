import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"): os.environ[k]="1"
import json, time, sys, platform
import numpy as np
from scipy.optimize import least_squares, minimize
import symbfitrs as sf
p=int(sys.argv[1]); n=4*p
rng=np.random.default_rng(20261216+p); A=rng.normal(size=(n,p))/np.sqrt(p); truth=rng.normal(size=p); y=np.tanh(A@truth)+0.1*np.sin(A@truth); x0=np.zeros(p)
def balanced(t):
    if len(t)==1: return t[0]
    m=len(t)//2
    return "("+balanced(t[:m])+"+"+balanced(t[m:])+")"
def calc(x,rows=slice(None)):
    a=A[rows]; z=a@x; return a,np.tanh(z)+0.1*np.sin(z)-y[rows],1-np.tanh(z)**2+0.1*np.cos(z)
def residual(x): return calc(x)[1]
def jac(x):
    a,r,d=calc(x); return a*d[:,None]
def fg(x,rows=slice(None)):
    a,r,d=calc(x,rows); return 0.5*np.mean(r*r), a.T@(r*d)/len(r)
targets=[1e-4,1e-8,1e-10,1e-12,1e-16,1e-20,1e-24]
history=[]
origin=0.0
best=float("inf")
def record(mse):
    global best
    if mse<best:
        best=float(mse); history.append((time.perf_counter()-origin,best))
def logged_residual(x):
    r=residual(x); record(np.mean(r*r)); return r
def logged_fg(x):
    f,g=fg(x); record(2*f); return f,g
def report(name,x,t,**kw):
    actual=float(np.mean(residual(x)**2))
    hits={str(e):next((float(ti) for ti,loss in history if loss<=e),None) for e in targets}
    print(json.dumps(dict(p=p,n=n,solver=name,time_to_target_s=hits,history=history,seconds=t,mse=float(np.mean(residual(x)**2)),relative_param_error=float(np.linalg.norm(x-truth)/np.linalg.norm(truth)),**kw)),flush=True)
name=sys.argv[2]
try:
    if name=="symbfitrs":
        v=[f"x{i}" for i in range(p)]; q=[f"a{i}" for i in range(p)]
        z=balanced([f"{a}*{b}" for a,b in zip(v,q)])
        t=time.perf_counter(); model=sf.compile(f"tanh({z})+0.1*sin({z})",variables=v,params=q); setup=time.perf_counter()-t
        t=time.perf_counter(); res=model.fit_with_history(A.T,y,p0=x0,budget_ms=60000)
        elapsed=time.perf_counter()-t
        # Rust history starts after data preparation; the unobserved setup/tail
        # is at most elapsed minus the final history timestamp. Use that as
        # a conservative upper bound on elapsed time of each internal hit.
        ht=np.asarray(res.history_ms)/1000; hl=np.asarray(res.history_loss)
        shift=max(0.0,elapsed-float(ht[-1])) if len(ht) else 0.0
        history.extend((float(a+shift),float(b)) for a,b in zip(ht,hl))
        if not len(ht) or not np.isclose(hl[-1],res.loss,rtol=1e-8,atol=0): raise RuntimeError("history loss mismatch")
        report(name,np.array(res.params),elapsed,status=res.status,setup_s=setup,nfev=res.nfev,history_offset_upper_s=shift,internal_history_s=ht.tolist(),reported_loss=float(res.loss))
    elif name=="scipy_lm":
        t=origin=time.perf_counter(); res=least_squares(logged_residual,x0,jac=jac,method="lm",max_nfev=100,ftol=1e-15,gtol=1e-15,xtol=1e-15)
        report(name,res.x,time.perf_counter()-t,nfev=res.nfev,status=str(res.status))
    elif name=="scipy_l_bfgs":
        t=origin=time.perf_counter(); res=minimize(logged_fg,x0,jac=True,method="L-BFGS-B",options={"maxiter":1000,"gtol":1e-15,"ftol":0.0})
        report(name,res.x,time.perf_counter()-t,nfev=res.nfev,status=str(res.status))
    else:
        t=origin=time.perf_counter(); x=x0.copy(); lr=0.05*p; batch=128; rs=np.random.default_rng(42)
        for e in range(2000):
            _,v=fg(x); old=x.copy(); x=x-lr*v
            for _ in range(max(1,n//batch)):
                ix=rs.integers(0,n,size=batch); v=v+fg(x,ix)[1]-fg(old,ix)[1]; old,x=x,x-lr*v
            mse=float(np.mean(residual(x)**2)); record(mse)
            if mse<=targets[-1] or time.perf_counter()-t>60: break
        report(name,x,time.perf_counter()-t,epochs=e+1,status="target" if np.mean(residual(x)**2)<=targets[-1] else "limit")
except Exception as ex:
    print(json.dumps(dict(p=p,solver=name,error=repr(ex))),flush=True)
    raise
