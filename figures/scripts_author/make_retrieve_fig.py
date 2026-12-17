"""Rank-1 on FaMoS when rigid ICP re-ranks the top k encoder candidates. Values read from Tab. retrieve of the .tex (before restructuring: rows 'Encoder & alone & k=3 & k=5 & k=10 & k=20')."""
import re,csv,sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=sys.argv[1]
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','TeX Gyre Termes','Times New Roman'],'mathtext.fontset':'stix','font.size':7,'axes.linewidth':0.5,'xtick.major.width':0.5,'ytick.major.width':0.5,'xtick.major.size':2.5,'ytick.major.size':2.5,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
BLUE=(0.21,0.49,0.74); INK='#333333'
# Okabe-Ito colours (colour-blind safe); each series also has its own marker, DGCNN encoders are dashed
D=[('FORMA-Compact, seed 1',[0.853,0.893,0.900,0.913,0.933],'o','-','#0072B2'),
   ('FORMA-Compact, seed 2',[0.820,0.887,0.913,0.927,0.933],'s','-','#56B4E9'),
   ('FORMA-Full (in-domain)',[0.880,0.920,0.920,0.933,0.940],'D','-','#7F7F7F'),
   ('FORMA-Open',[0.887,0.927,0.940,0.947,0.953],'^','-','#D55E00'),
   ('FORMA-DGCNN, seed 1',[0.860,0.907,0.940,0.933,0.940],'v','--','#009E73'),
   ('FORMA-DGCNN-Open, seed 1',[0.920,0.947,0.940,0.953,0.953],'P','--','#CC79A7')]
X=[0,1,2,3,4]; XL=['alone','3','5','10','20']
fig,ax=plt.subplots(figsize=(3.3,2.6))
ax.axhline(0.947,color=INK,lw=0.8,ls=':'); ax.text(4.36,0.947,'rigid ICP,\nall pairs',va='center',ha='left',fontsize=6,color=INK,clip_on=False)
for name,v,m,ls,c in D:
    ax.plot(X[1:],v[1:],ls=ls,marker=m,ms=4.2,lw=1.1,color=c,label=name,mfc=c,mec='white',mew=0.5)
    ax.plot(X[:2],v[:2],ls=ls,lw=0.7,color=c,alpha=0.55)
    ax.plot([0],[v[0]],marker=m,ms=4.2,color=c,mfc='white',mec=c,mew=0.9,ls='none')
ax.set_xticks(X); ax.set_xticklabels(XL); ax.set_xlim(-0.3,4.3); ax.set_ylim(0.80,0.965)
ax.set_yticks([0.80,0.85,0.90,0.95]); ax.grid(axis='y',color='#e6e6e6',lw=0.4); ax.set_axisbelow(True)
ax.set_xlabel('candidates re-ranked per query, $k$ (of 149)'); ax.set_ylabel('rank-1 on FaMoS')
ax.legend(frameon=False,fontsize=6,loc='lower right',handlelength=2.4,labelspacing=0.25,borderaxespad=0.2)
fig.subplots_adjust(left=0.13,right=0.85,top=0.97,bottom=0.16)
fig.savefig(OUT+'/fig_retrieve_verify.pdf'); fig.savefig(OUT+'/fig_retrieve_verify.png',dpi=220)
with open(OUT+'/fig_retrieve_verify.values.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['encoder']+['rank1_'+x for x in XL]); [w.writerow([n]+v) for n,v,_,_,_ in D]; w.writerow(['rigid ICP, all pairs',0.947])
