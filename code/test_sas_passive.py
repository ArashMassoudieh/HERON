"""Check of the passive-storage (W0) and partition-factor (kappa) gradients of the age/tracer
adjoint against central finite differences, plus the SAS-parameter gradient with both switched on.

usage: python3 test_sas_passive.py
"""
import sys
import numpy as np
from sas.ages import AgeModel, LEARNED, YOUNG, POWER, tracer_loss
from sas.truth import structure, kappa, flow_truth, tracer_input
from resnet.synthetic import forcing
P, PET = forcing(3, 0); T=len(P); CP=tracer_input(T)
for deep in (0.0, 0.004):
    st=structure(deep>0); S,F=flow_truth(P,PET,m=1,deep_loss=deep)
    c0=np.array([[-8.,-8.],[2.5,2.5]]); b=np.array([1.,0.])
    for kind in (LEARNED, YOUNG):
        am=AgeModel(st,[kind]*len(st.edges),kappa(st),K=200)
        rng=np.random.default_rng(1); par=am.init_params(rng)
        kap0=kappa(st).copy(); kap0[0,1]=0.3   # partial chloride exclusion by ET
        W0=np.array([40.,120.])
        mask=np.arange(T)>=200
        Cobs=am.forward(par,P,b,S,F,CP,c0,W0=W0,kappa=kap0)["C"]+np.random.default_rng(2).normal(0,.2,(T,2))
        def L(par=par,W0=W0,kap=kap0):
            return tracer_loss(am.forward(par,P,b,S,F,CP,c0,W0=W0,kappa=kap)["C"],Cobs,mask)[0]
        fw=am.forward(par,P,b,S,F,CP,c0,store=True,W0=W0,kappa=kap0)
        Lv,gC=tracer_loss(fw["C"],Cobs,mask)
        g,Sb,kb,gW=am.adjoint(par,P,b,S,F,fw,gC,W0=W0,full=True)
        hh=1e-3; fdW=[]
        for i in range(2):
            wp,wm=W0.copy(),W0.copy(); wp[i]+=hh; wm[i]-=hh; fdW.append((L(W0=wp)-L(W0=wm))/(2*hh))
        fdk=[]
        for (e,r) in [(0,1),(1,1),(2,1),(2,0)]:
            kp,km=kap0.copy(),kap0.copy(); kp[e,r]+=1e-4; km[e,r]-=1e-4; fdk.append(((e,r),kb[e,r],(L(kap=kp)-L(kap=km))/2e-4))
        idx=rng.choice(am.n_params,min(6,am.n_params),replace=False); fdp=[]
        for k in idx:
            pp,pm=par.copy(),par.copy(); pp[k]+=1e-4; pm[k]-=1e-4; fdp.append((L(par=pp)-L(par=pm))/2e-4)
        print("deep",deep,"kind",kind,"L",round(Lv,4))
        print("  W0 adj",gW,"fd",np.array(fdW))
        for x in fdk: print("  kap",x)
        print("  par max rel err",np.abs(g[idx]-fdp).max()/np.abs(fdp).max())
        am.kappa=kappa(st)
