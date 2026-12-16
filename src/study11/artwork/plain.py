"""Rebuild the seven separate single-column experimental figures from the logged panels."""
from pathlib import Path
import csv
from study10.artwork.terrain import dates,worst_segment
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import t

root=Path(__file__).resolve().parents[1]
ink='#1b1b1b';blue='#123e68';red='#883528';grey='#525252'
mpl.rcParams.update({'font.family':'Times New Roman','font.size':8.5,'axes.labelsize':9,
    'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':ink,'xtick.color':ink,'ytick.color':ink,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
    'pdf.fonttype':42,'pdf.compression':9,'lines.linewidth':1.18,'lines.markersize':3.4,
    'legend.frameon':False,'legend.fontsize':8,'legend.borderaxespad':.18,'legend.labelspacing':.23,
    'legend.handletextpad':.4,'legend.handlelength':1.8,'legend.columnspacing':1.0})
def read(f):
    with f.open(encoding='utf8',newline='') as h:return list(csv.DictReader(h))
def axes(xlabel,ylabel,h=112,l=32):
    fig=plt.figure(figsize=(249/72,h/72))
    a=fig.add_axes((l/249,26/h,(241-l)/249,(h-32)/h))
    a.set_axisbelow(True)
    a.grid(axis='y',color='#dedede',linewidth=.4)
    a.tick_params(length=2.5,width=.55,pad=2)
    a.set_xlabel(xlabel,labelpad=1.4);a.set_ylabel(ylabel,labelpad=2.5)
    return a
def save(a,name,out):
    f=a.figure
    f.canvas.draw()
    bb=a.get_tightbbox(f.canvas.get_renderer())
    assert min(bb.x0,bb.y0)>-1.0 and bb.x1<f.bbox.width+1 and bb.y1<f.bbox.height+1,(bb,name)
    f.savefig(out/(name+'.pdf'),metadata=dict(CreationDate=None,ModDate=None))
    plt.close(f)
def main(out):
    out.mkdir(exist_ok=True,parents=True)
    ts,drop,mean,v0,v1=worst_segment()
    a=axes('101-point estimate (m/s)','Cellwise peak (m/s)',104,32)
    import gzip
    with gzip.open(root.parent/'study10/flightcompare/violations.csv.gz','rt',encoding='utf8',newline='') as f:
        obs=list(csv.DictReader(f))
    assert len(obs)==1649 and all(i['arm']=='legacy' for i in obs)
    assert len({(i['session'],i['seed'],i['sortie'],i['t']) for i in obs})==1618
    est,peak,fine=[np.array([float(i[k]) for i in obs]) for k in ('v101','v_exact','v1001')]
    assert max(est)<3<min(peak) and sum(peak>6)==183 and sum(fine<=3)==163
    assert abs(max(peak)-v0)<1.e-6
    for ok,col,shape,fill in [(fine>3,blue,'o',True),(fine<=3,red,'^',False)]:
        a.scatter(est[ok],peak[ok],s=6 if fill else 9,marker=shape,facecolors=col if fill else 'none',
                  edgecolors='none' if fill else col,lw=.48,alpha=.55 if fill else .95)
    a.set_yscale('log')
    a.set(xlim=(-.03,3.05),ylim=(2.8,31.5),xticks=[0,.5,1,1.5,2,2.5,3],xticklabels=['0','0.5','1','1.5','2','2.5','3'],
          yticks=[3,5,8,12,20,30],yticklabels=['3','5','8','12','20','30'])
    a.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    save(a,'peaks',out)
    a=axes('Excess speed (m/s)','UAV segments',104,32)
    edges=np.arange(-5,1.51,.25)
    h,_=np.histogram(np.log10(peak-3),edges)
    assert h.sum()==len(peak)
    a.bar((edges[1:]+edges[:-1])*.5,h,width=.222,color=blue,edgecolor='none')
    a.set(xticks=range(-5,2),xticklabels=[r'$10^{'+str(k)+'}$' for k in range(-5,2)],
          yticks=[0,50,100,150,200],ylim=(0,210),xlim=(-5.08,1.58))
    print('violation histogram',h)
    save(a,'excess',out)
    raw=dates()
    a=axes('Day of month','Slots over limit (%)',106)
    for start,shape,col,label in [(0,'o',blue,'September'),(28,'^',red,'November')]:
        a.plot(range(1,29),raw['legacy'][0][start:start+28],shape,color=col,ms=3.15,mew=.6,
               mfc=col if not start else 'white',label=label)
    assert max(raw['current'][0])==0
    a.set(xlim=(.6,28.5),ylim=(0,7.9),xticks=[1,7,14,21,28],yticks=[0,2,4,6])
    a.legend(ncol=2,loc='upper center')
    save(a,'violations',out)
    # Paired date effects under fixed online fleet reservation budgets.
    rows=read(root/'fusion/summary.csv')
    a=axes('Reservations allowed per window','Daily gain (pp)',115,34)
    a.axhline(0,ls=':',color=ink,lw=.7)
    for code,name,col,shape,off in [('reach','vs. Entry',blue,'o',-.085),('v10','vs. Point',red,'s',.085)]:
        rr=sorted((v for v in rows if v['arm']==code),key=lambda v:int(v['cap']))
        assert [int(x['cap']) for x in rr]==[60,90,120,240]
        g=np.array([float(i['diff']) for i in rr])
        e=np.array([float(i['hi']) for i in rr])-g
        a.errorbar(np.arange(4)+off,g,yerr=e,ls='none',marker=shape,color=col,ms=3.65,
                   capsize=2.6,elinewidth=.85,capthick=.8,mfc='white' if off>0 else col,label=name)
    a.set(xticks=range(4),xticklabels=['60','90','120','240'],xlim=(-.44,3.46),ylim=(-1.02,1.76),yticks=[-1,-.5,0,.5,1,1.5])
    a.legend(loc='upper left',handlelength=1.2,handletextpad=.28,borderpad=.12,fontsize=7.6)
    save(a,'daily',out)
    # Each paired job contributes to at most one bar.
    bounds=[(4,6),(7,10),(11,18),(19,34),(35,48)]
    import gzip
    g=[dict(level=f'{lo}-{hi}',gain=0,loss=0) for lo,hi in bounds]
    with gzip.open(root/'test/df.csv.gz','rt',encoding='utf8') as u,gzip.open(root/'test/nostage.csv.gz','rt',encoding='utf8') as v:
        for r,s in zip(csv.DictReader(u),csv.DictReader(v),strict=True):
            assert all(r[k]==s[k] for k in ('session','seed','vehicle','job','depth'))
            i,=[j for j,(l,h) in enumerate(bounds) if l<=int(r['depth'])<=h]
            x,y=int(r['finish'])>=0,int(s['finish'])>=0
            g[i]['gain']+=int(x and not y)
            g[i]['loss']+=int(y and not x)
    assert sum(i['gain'] for i in g)==6256 and sum(i['loss'] for i in g)==1337
    a=axes('Intermediate layers','Exclusive deliveries',115,38)
    x=np.arange(5)
    a.bar(x-.18,[int(i['gain']) for i in g],width=.35,color=blue,label='DAGFleet')
    a.bar(x+.18,[int(i['loss']) for i in g],width=.35,edgecolor=ink,lw=.6,color='#d0d0d0',label='Now')
    a.set(xticks=x,xticklabels=[i['level'].replace('-','–') for i in g],ylim=(0,1880),yticks=[0,500,1000,1500],xlim=(-.62,4.62))
    a.legend(ncol=2,loc='upper right',borderpad=.18)
    save(a,'depth',out)
    s=read(root/'sensitivity/summary.csv')
    assert len(s)==24
    a=axes('Workflows per vehicle','Delivery gain (pp)',117,32)
    a.axhline(0,ls=':',color=ink,lw=.75)
    for code,name,col,shape,ls,off in [('flat','vs. Flat',blue,'o','-',-.05),('v10','vs. Point',red,'s','--',.05)]:
        rows=sorted([r for r in s if float(r['mb'])==1 and r['arm']==code],key=lambda r:int(r['batch']))
        assert [int(i['batch']) for i in rows]==[1,2,4,8]
        d=np.array([float(i['delta']) for i in rows]);e=np.array([float(i['hi']) for i in rows])-d
        a.errorbar(np.arange(4)+off,d,yerr=e,ls=ls,marker=shape,color=col,ms=3.1,capsize=2.2,
                   elinewidth=.75,capthick=.75,lw=.95,mfc='white' if off>0 else col,label=name)
    a.set(xticks=range(4),xticklabels=[1,2,4,8],xlim=(-.25,3.25),ylim=(-.65,3.07),yticks=[0,1,2,3])
    a.legend(loc='upper left')
    save(a,'load',out)
    a=axes('Input per workflow (MB)','Delivery rate (%)',117)
    for code,name,col,marker,ls in [('df','DAGFleet',blue,'o','-'),('v10','Point',red,'s','--'),('flat','Flat',grey,'^','-.')]:
        rows=sorted([r for r in s if int(r['batch'])==4 and r['arm']==code],key=lambda r:float(r['mb']))
        assert [float(i['mb']) for i in rows]==[.5,1,2,4,8]
        a.plot(range(5),[float(i['rate']) for i in rows],color=col,marker=marker,ls=ls,ms=3.7,mfc=col if code=='df' else 'white',label=name)
    a.set(xticks=range(5),xticklabels=['0.5','1','2','4','8'],xlim=(-.09,4.1),ylim=(37.5,48.6),yticks=[38,40,42,44,46,48])
    a.legend(loc='lower left')
    save(a,'payload',out)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=root/'build/plain/src/figures')
    main(parser.parse_args().out)
