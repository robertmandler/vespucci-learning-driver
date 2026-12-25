"""What was going on when a practice try failed? py why_missed.py <driver.npz>"""
import sys; from learn import *
B=use('numpy',5); z=np.load(sys.argv[1]); pi=Net(B,SEES,DOES); pi.p=[z[f'p{i}'].astype(float) for i in range(6)]
def go(title, change=None, seeds=range(50000,50060), n=400):
    T=Trucks(B,seeds,n); T.crowd=.65
    if change: change(T); T.start(B.arr(np.ones(n))>0)
    live=~T.dead; N=live.sum(); H=T.hilly[T.on]*57.3*.55; res=np.full(n,'fine    ',dtype=object); v=np.zeros(n); tilt=np.zeros(n); when=np.zeros(n)
    for _ in range(540):
        v0,t0=T.v.copy(),T.tilt(); _,e,w=T.move(pi(T.look())); d=live&e
        for k,m in (('person',w['person']),('touched',w['hit']&~w['person']),('left',w['out'])): res[d&m]=k
        v[d],tilt[d],when[d]=v0[d],t0[d]*57.3,T.t[d]; live&=~e
        if not live.any(): break
    ok=~T.dead; out={k:round(100*np.mean(res[ok]==k),1) for k in ('touched','person','left')}; print(f'{title:34s}',out,'| fails per 100, by hill thirds:',[round(100*np.mean(res[k]!='fine    ')) if (k:=ok&(H>=a)&(H<b)).any() else '-' for a,b in ((0,3.),(3.,6.),(6.,99))],'| speed at touch',round(float(np.median(v[res=='touched'])),2),'| in first 2 s:',round(100*np.mean(when[ok&(res!='fine    ')]<2)),'%  tilt',np.round(np.percentile(tilt[res=='touched'],[10,50,90]),0),flush=True)
go('as practised'); go('nobody about',lambda T:setattr(T,'crowd',-1.)); go('no hills',lambda T:setattr(T,'hilly',T.hilly*0)); go('no quirks or noise',lambda T:setattr(T,'rough',False))
