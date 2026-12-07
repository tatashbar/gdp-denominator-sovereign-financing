"""Stable-factor reconstruction of finite conditional-forecast paths and boundary residuals."""
import math
a=.8; R=1.01; phi=1.5
f0=a*(R+1); f1=-a*R
def param(alpha):
    Al=a*R*(phi-alpha); B=phi-Al+a*(alpha-R); C=-1-a*(alpha-R)
    d=math.sqrt(B*B-4*C*Al)
    z=sorted(((-B+d)/(2*C),(-B-d)/(2*C)),key=abs)
    return Al,B,C,*z
def q(alpha,T):
    Al,B,C,r,s=param(alpha)
    K=(B*f1/Al-f0)/Al
    ar=K/(1/r-(r/s)**T/s)
    path=[ar*(r**j)*(1-(r/s)**(T-j)) for j in range(T)]
    path[0]+=f1/Al
    ext=[0]+path+[0]
    err=max(abs(Al*ext[j]+B*ext[j+1]+C*ext[j+2]-(f0 if j==0 else f1 if j==1 else 0)) for j in range(T))
    norm=max(abs(x) for x in path)
    assert err<4e-14*max(1,norm)
    if alpha==0: assert abs(path[-1])>.1*abs(r)**(T-1)
    else: assert norm<2
    return path[0],norm,path[-1],err
for alpha in [0,1]:
    Al,B,C,r,s=param(alpha)
    K=(B*f1/Al-f0)/Al
    print('alpha',alpha,'roots',r,s,'limit impact',K*r+f1/Al)
    for T in [10,20,40,80]:
        print(T, q(alpha,T))
assert abs(q(0,10)[0]-q(0,80)[0])<.001
assert q(0,80)[1]>1e13
print('PASS')
