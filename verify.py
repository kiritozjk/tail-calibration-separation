"""Exact rational witness checks + independent quadrature (Python 3, SciPy)."""
from fractions import Fraction as F
from math import exp,log
from scipy.integrate import quad

beta=[2,3,4]
c=[F(9,80),-F(1,2),F(63,160)]
B=[F(b,b-1) for b in beta]
C=[F(2*b,2*b-1) for b in beta]
assert sum(x*y for x,y in zip(c,B))==sum(x*y for x,y in zip(c,C))==0
delta=[x*(z-y) for x,y,z in zip(c,B,C)]
assert delta==[-F(3,40),F(3,20),-F(3,40)]
assert sum(B)/3==F(29,18)
assert sum(d*F(1,2)**b for d,b in zip(delta,beta))/sum(B)==-F(9,9280)
assert F(1,2)*(F(1,4)+F(1,64))-F(1,8)==F(1,128)
assert F(3,8)*2+F(5,8)*F(6,5)==F(3,2)
print("Rational checks PASS; discrepancies 1/128 and -9/9280")

models=[[(1.,3,[(3/8,2),(5/8,6)])],
        [(1/3,b,[(float(1-q),b),(float(q),2*b)]) for b,q in zip(beta,c)]]
def a(g,t):
    return g/(g-1)-exp(-(g-1)*t)/(g-1)
def tail(comps,v):
    return sum(q*exp(-g*max(v,0)) for q,g in comps)
def at(model,t):
    return sum(p*sum(q*a(g,t) for q,g in comp) for p,b,comp in model)
def close(a,b):
    assert abs(a-b)<2e-9,(a,b)
count=0
for m in models:
    for t in [0.,.3,1.,3.,8.,16.]:
        # integrate over U=t-L after removing common exp(-t)
        den=sum(p*(1+quad(lambda u:exp(u)*tail(comp,u),0,t)[0])
                for p,b,comp in m)
        close(den,at(m,t));count+=1
        bf=sum(p*a(b,t) for p,b,comp in m)
        bf_q=sum(p*(1+quad(lambda u:exp((1-b)*u),0,t)[0]) for p,b,comp in m)
        close(bf,bf_q);count+=1
        for x in [0.,.1,log(2),1.,4.,10.]:
            raw=0.; pred=0.; truth=0.
            for p,b,comp in m:
                # Split at -x,0: avoids numerical integration across corners.
                raw+=p*(quad(lambda u:exp(u),-float("inf"),-x)[0]
                        +quad(lambda u:exp(u-b*(u+x)),-x,0)[0]
                        +quad(lambda u:exp(u)*tail(comp,u)*exp(-b*x),0,t)[0])
                aj=sum(q*a(g,t) for q,g in comp)
                bj=b/(b-1)
                pred+=p*(bj*exp(-x)+(aj-bj)*exp(-b*x))
                # true survival of Y above t+x, integrated over L
                truth+=p*(quad(lambda u:exp(u),-float("inf"),-x)[0]
                          +quad(lambda u:exp(u)*tail(comp,u+x),-x,t)[0])
            close(raw/den,pred/at(m,t));count+=1
            close(truth/den,exp(-x)*at(m,t+x)/at(m,t));count+=1
        for w in [.001,.02,.125,.5,.8,.99]:
            raw=0.;pred=0.
            for p,b,comp in m:
                z=-log(w)/b
                # integrate V density over [z,infinity), splitting at z+t
                for q,g in comp:
                    raw+=p*q*(quad(lambda v:g*exp(-g*v+v-z),z,z+t)[0]
                              +quad(lambda v:g*exp(-g*v+t),z+t,float("inf"))[0])
                    pred+=p*q*a(g,t)*w**(g/b)
            close(raw/den,pred/at(m,t));count+=1
print("Independent finite-threshold integral checks PASS:",count)
print("Both analytic nonimplications verified (quadrature is corroboration, not proof).")
