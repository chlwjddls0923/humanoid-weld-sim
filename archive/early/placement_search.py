import numpy as np, feasibility as F
seeds=[np.array(s) for s in ([0.3,-0.3,0,1.0,0,0,0],[-0.5,-0.3,0.3,1.2,0,0,0],[-0.8,-0.2,0,0.5,0,-0.5,0],[0,0,0,0.3,0,0,0],[-0.3,-0.6,0.5,1.5,0.5,0,0])]
def line_ok(X0,Z0,yc,base=np.zeros(6),L=0.25):
    worst=0
    q=None
    for s in np.linspace(0,1,9):
        p=np.array([X0,yc+L/2-s*L,Z0])
        if q is None:
            best=min((F.ik(p,base,sd,iters=300) for sd in seeds),key=lambda r:r[1]); q=best[0]; e=best[1]
        else:
            q,e,_=F.ik(p,base,q,iters=100)
        worst=max(worst,e)
    return worst
res=[]
for X0 in np.arange(0.15,0.46,0.05):
  for Z0 in np.arange(0.55,1.06,0.05):
    for yc in (-0.10,-0.15,-0.20,-0.25):
      w=line_ok(X0,Z0,yc)
      if w<1e-3: res.append((X0,Z0,yc))
print('nominal reachable', len(res))
good=[]
for X0,Z0,yc in res:
    worst=0
    for b in ([0.05,0.05,0,np.radians(5),0,0],[-0.05,-0.05,0,np.radians(-5),0,0],[0.05,-0.05,0,np.radians(-5),0,0],[-0.05,0.05,0,np.radians(5),0,0]):
        worst=max(worst,line_ok(X0+0.0,Z0,yc,np.array(b)))
        if worst>1e-3: break
    if worst<1e-3: good.append((round(X0,2),round(Z0,2),yc))
print('robust to ±50mm/±5°:', good)
