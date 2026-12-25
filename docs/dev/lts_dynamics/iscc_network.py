"""The strand network of one periodic band of a Rutherford cable (R. De Maria, thesis, Rome 2004; ROXIE's model), reduced to
a state that is the same in every band: steady state against Wilson's 1/120 and time constants against Verweij's fit.
A feasibility check for LTS_DYNAMICS.md section 4, not the implementation. Run: python docs/dev/lts_dynamics/iscc_network.py"""

import numpy as np
MU0=4e-7*np.pi
def network(N,Lp,Rc,w,h,Ra=None):
    """Periodic band of a Rutherford cable, state the same in every band: I = -lb T (dA/dt at the strands). Returns x, y, T"""
    n=N//2; lb=Lp/N
    x=np.r_[(np.arange(n)+.5)*w/n, w-(np.arange(n)+.5)*w/n]-w/2; y=np.r_[np.full(n,h/4),np.full(n,-h/4)]
    G=np.zeros((N,N))
    def link(p,q,g): G[p,p]+=g; G[q,q]+=g; G[p,q]-=g; G[q,p]-=g
    for i in range(n):
        link(i,n+(n-1-i),1/Rc)                      # the strand underneath
        if i<n-1: link(i,n+(n-2-i),1/Rc)            # and the next one it crosses in this band
    if Ra:
        for p in range(N): link(p,(p+1)%N,1/Ra)
    C=np.tril(np.ones((N,N)),-1)+0.5*np.eye(N)      # potential at the middle of segment p from the emf of the segments before
    P=np.eye(N)-1/N                                  # the emf round the loop of positions has no mean (the cable's own voltage per length)
    return x,y,lb*P@C.T@G@C@P                     # symmetric: the power is U^T G U with the potentials U = C P e
Lp,Rc=0.1,100e-6
print(" N  steady m' over Wilson   tau network(this)  Verweij fit  [ms]")
for N in (8,16,28,36,40):
    h=2e-3; w=N/4*h; x,y,T=network(N,Lp,Rc,w,h)
    I=-T@(-x*1.0)                                   # dB/dt = 1 T/s along y: A_z = -B x  -> dA/dt = -x
    m=I@x; wil=Lp*N*(N-1)*w*w/(120*Rc)
    d=np.hypot(x[:,None]-x[None],y[:,None]-y[None]); a=0.5*h/2*0.7788; L=-MU0/(2*np.pi)*np.log(np.where(d>0,d,a))
    ev=np.linalg.eigvals(T@L); tau=ev.real.max(); assert abs(ev.imag).max()<1e-9*tau and ev.real.min()>-1e-9*tau, (ev.real.min(), abs(ev.imag).max())
    print(f"{N:3d}   {m/wil:8.4f}   {'%.3f'%(1e3*tau):>12}   {1e3*1.65e-8*Lp*(N*N-4*N)/Rc:9.3f}")
x,y,T=network(28,Lp,Rc,14e-3,2e-3); print("strand currents across the width, top layer:",np.round(-T@(x)/np.abs(T@x).max(),3)[:14])
