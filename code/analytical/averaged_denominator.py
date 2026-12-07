import numpy as np
from numpy.polynomial import Polynomial as P
x=P([0,1]); R=1.01; phi=1.5
for a in [.6,.9,1.4,2.0]:
 for m in [0,1,2,3,4,8,12]:
  Q=P([0]) if m==0 else P([(m-l)/m for l in range(m)])
  S=phi*x-1+a*(x-1)*(R*phi*x-R+(1-R*x)*Q)
  inz=sorted([z for z in S.roots() if abs(z)<1-1e-9],key=lambda z:abs(z))
  print(a,m,len(inz),inz,'alt',S(-1),'physical projection values',[z*((R+1)-R*z) for z in inz])
