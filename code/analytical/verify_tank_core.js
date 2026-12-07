"use strict";
const A=require("node:assert/strict");
const R=1.01, phi=1.5, debt=.16, G=.1, beta=1/R;
function roots(a,alpha){
  const rl=R*(phi-alpha),rc=alpha-R;
  const c=-1-a*rc,b=phi-a*rl+a*rc,d=a*rl;
  const ds=b*b-4*c*d;
  if(ds<0) throw Error("complex case outside this reproducer");
  return {r:[(-b+Math.sqrt(ds))/(2*c),(-b-Math.sqrt(ds))/(2*c)], c,b,d};
}
const threshold0=1/(2*R),thresholdN=(phi+1)/(2*(R*phi-1));
A(threshold0<.8&&.8<thresholdN&&thresholdN<2.6);
for(const a of [.2,.8,2.6]){
  for(const alpha of [0,1,phi,phi+1]){
    const q=roots(a,alpha), stable=q.r.filter(x=>Math.abs(x)<1).length;
    const expected=alpha===0?(a<threshold0?1:0):alpha===1?(a<thresholdN?1:0):1;
    A(stable===expected);
    if(!stable){
      const defect=R+1-R*q.r.reduce((m,x)=>m+1/x,0);
      A(defect>0);
    }
  }
}
const h=.9,C=1-G,w=.95,Ms=1+1/C,Cs=(1-h)*C,den=1+w/C,Dw=1/den,Aw=2*h*w/den;
const a=debt*Dw/Cs, ky=(1-Ms*Aw)/Cs,s=1/4000;
const E=s*2*(1+beta)*(Math.abs(ky)+a*(R+1));
A(E<.01010);
const inv=q=>1/(Math.abs(q.c)*q.r.reduce((p,z)=>p*Math.abs(Math.abs(z)-1),1));
for(const alpha of [1,phi,phi+1]) A(inv(roots(a,alpha))*E<1);
const q=roots(a,0), left=inv(q), f=a*(2*R+1);
const head=Math.abs(a*(R+1-R*q.r.reduce((m,x)=>m+1/x,0))/(q.c*q.r[0]*q.r[1]));
const error=2*left*E*(left*f/(1-left*E));
A(head>.978&&error<.390);
for(const psi of [.20,.80]){
  const ss=R*(1-psi),xx=R*.8*psi;
  A(ss<1);
  A((xx<(1+ss)/2)===(psi===.20));
}
console.log({threshold0,thresholdN,a,ky,E,head,error,checks:"PASS"});
