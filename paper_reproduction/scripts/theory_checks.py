"""Numerical sanity checks for analytical statements; not empirical performance evidence."""
import json,numpy as np
from scipy.special import softmax
rng=np.random.default_rng(8044);r=np.array([1.,2.,3.,4.,5.]);D=4.
def tilt(l,m):
    lo,hi=-300.,300.
    for _ in range(100):
        a=(lo+hi)/2;p=softmax(l+a*r)
        if p@r<m:lo=a
        else:hi=a
    return softmax(l+(lo+hi)/2*r)
max_j=0.;max_w1=0.;max_kl=0.;max_rps=0.;min_eig=1.
for _ in range(300):
    l=rng.normal(0,2.5,5);m=rng.uniform(1.001,4.999);p=tilt(l,m)
    A=np.diag(p)-np.outer(p,p);v=A@r;V=r@v;J=A-np.outer(v,v)/V
    fd=np.column_stack([(tilt(l+np.eye(5)[j]*1e-5,m)-tilt(l-np.eye(5)[j]*1e-5,m))/2e-5 for j in range(5)])
    max_j=max(max_j,float(np.max(abs(fd-J))));assert np.linalg.norm(J@np.ones(5))<1e-10 and np.linalg.norm(J@r)<1e-10
    min_eig=min(min_eig,np.linalg.eigvalsh(J).min());assert np.linalg.norm(J,2)<=.5000001
    assert abs(v).sum()/V<=2.0000001
    m2=rng.uniform(1.001,4.999);q=tilt(l,m2);dist=np.abs(np.cumsum(p-q)[:-1]).sum();max_w1=max(max_w1,abs(dist-abs(m-m2)))
    p0=rng.dirichlet(np.ones(5));m0=p0@r
    KL=np.sum(p0*np.log(p0/p));RPS=np.square(np.cumsum(p-p0)[:-1]).sum()
    max_kl=max(max_kl,2*(m-m0)**2/D**2-KL);max_rps=max(max_rps,(m-m0)**2/4-RPS)
    small=int(np.searchsorted(r,m))-1;lower=(m-r[small])*(r[small+1]-m);upper=(m-1)*(5-m)
    assert p@((r-m)**2)>=lower-1e-8 and p@((r-m)**2)<=upper+1e-8
assert max_j<2e-8 and max_w1<1e-9 and max_kl<1e-10 and max_rps<1e-10 and min_eig>-1e-10
# Conditional ridge row deletion and self-influence identity.
X=rng.normal(size=(90,27));z=rng.normal(size=90);lam=.005;G=X.T@X+len(X)*lam*np.eye(27);w=np.linalg.solve(G,X.T@z)
H=X@np.linalg.solve(G,X.T);e=z-X@w
err=0.
for j in range(len(z)):
    k=np.arange(len(z))!=j;wr=np.linalg.solve(X[k].T@X[k]+len(X)*lam*np.eye(27),X[k].T@z[k])
    err=max(err,abs(X[j]@(w-wr)-H[j,j]*e[j]/(1-H[j,j])))
assert err<1e-10
out={'random_probability_cases':300,'max_jacobian_fd_error':max_j,'max_wasserstein_identity_error':max_w1,'max_KL_bound_violation':max_kl,
     'max_RPS_bound_violation':max_rps,'min_J_eigenvalue':min_eig,'max_ridge_LOO_identity_error':err,'status':'pass'}
print(json.dumps(out,indent=2))
