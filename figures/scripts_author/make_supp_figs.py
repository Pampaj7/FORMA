"""Figures that replace Tab. lossabl and Tabs. rankstab / rankstab_xt.
Values are read from the table bodies of the v12 .tex; a CSV of the plotted values is written next to each PDF."""
import re,csv,sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
TEX=sys.argv[1]; OUT=sys.argv[2]
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','TeX Gyre Termes','Times New Roman'],'mathtext.fontset':'stix',
 'font.size':7,'axes.linewidth':0.5,'xtick.major.width':0.5,'ytick.major.width':0.5,'xtick.major.size':2.5,'ytick.major.size':0,
 'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
BLUE=(0.21,0.49,0.74); INK='#333333'; GRID='#dddddd'
src=open(TEX).read(); sup=src[src.index('\\appendix'):]
def body(lab):
    i=sup.index('\\label{'+lab+'}'); e=sup.index('\\end{table',i); return re.sub(r'\\cellcolor\{[^}]*\}','',sup[i:e])
num=lambda s: float(s.replace('$-$','-').replace('+','').replace('\\textbf{','').replace('}',''))
def cell(c):
    c=c.strip().rstrip('\\').strip()
    m=re.search(r'\\ci\{(.*?)\}\{(.*?)\}\{(.*?)\}\s*$',c)
    if m:
        v=re.sub(r'\\textbf\{([^}]*)\}',r'\1',m.group(1)); return num(v),num(m.group(2)),num(m.group(3))
    if c in('--',''): return None
    return num(c),None,None

# ---------------------------------------------------------------- loss ablation
def lossabl():
    b=body('supp:tab:lossabl'); blocks=re.split(r'\\midrule',b)
    want={'Spearman correlation':'spearman','Median absolute error':'mm','Cost of changing the discretization ($\\Delta$, pooled)':'disc'}
    data={}; ref={}
    for blk in blocks:
        key=[v for k,v in want.items() if k in blk]
        if not key: continue
        for row in blk.split('\\\\'):
            c=row.split('&')
            if len(c)!=6: continue
            arm=c[0].strip(); rd=c[1].strip()
            vals=[cell(x) for x in c[2:]]
            if 'reference' in arm: ref[(key[0],rd)]=[v[0] for v in vals]
            elif arm.startswith('without'): data[(key[0],arm,rd)]=vals
    doms=['HIFI3D','FaceScape','FaceVerse','FaceVerse neutral']
    arms=[('without $L_S$','o','without stress $L_S$'),('without $L_R$','s','without ranking $L_R$'),('without $L_{id}$','^','without identity $L_{id}$')]
    panels=[('spearman','$\\Delta$ Spearman with the reference','higher agreement $\\rightarrow$',['FR','SR']),
            ('mm','$\\Delta$ median $|d_F-\\mathrm{FR}|$ (mm)','$\\leftarrow$ lower error',['FR']),
            ('disc','$\\Delta$ cost of changing the discretization','smaller cost $\\rightarrow$',['FR','SR'])]
    fig,axs=plt.subplots(1,3,figsize=(6.9,2.25),sharey=True,gridspec_kw={'wspace':0.08,'width_ratios':[1,1,1]})
    rows=[]
    for ax,(key,xl,direc,rds) in zip(axs,panels):
        ax.axvline(0,color='#888888',lw=0.6,zorder=1)
        for di,d in enumerate(doms):
            if di%2==0: ax.axhspan(di-0.5,di+0.5,color='#f5f5f5',zorder=0,lw=0)
            for ai,(arm,mk,_) in enumerate(arms):
                for ri,rd in enumerate(rds):
                    v=data[(key,arm,rd)][di]
                    y=di+(ai-1)*0.26+((ri-0.5)*0.11 if len(rds)==2 else 0)
                    if v[1] is not None: ax.plot([v[1],v[2]],[y,y],color=INK,lw=0.6,zorder=2,solid_capstyle='butt')
                    ax.plot(v[0],y,mk,ms=3.4,mfc=INK if rd=='FR' else 'white',mec=INK,mew=0.7,zorder=3)
                    rows.append([key,d,arm.replace('$',''),rd,v[0],v[1],v[2],ref[(key,rd)][di]])
            r=ref[(key,'FR')][di]; txt=('%.3f'%r if key!='mm' else '%.2f'%r)
            if (key,'SR') in ref: txt+=' / %.3f'%ref[(key,'SR')][di]
            ax.text(0.985,di-0.40,txt.replace('-','\u2212'),transform=ax.get_yaxis_transform(),ha='right',va='center',fontsize=5.5,color='#777777')
        ax.set_ylim(len(doms)-0.5,-0.5); ax.set_xlabel(xl,labelpad=2)
        ax.set_title(direc,fontsize=6,color='#777777',pad=2,loc='center')
        ax.tick_params(axis='x',pad=1.5); ax.grid(axis='x',color=GRID,lw=0.4,zorder=0)
    axs[0].set_yticks(range(len(doms))); axs[0].set_yticklabels(['HIFI3D','FaceScape','FaceVerse','FaceVerse\nneutral'])
    h=[Line2D([],[],marker=mk,ls='',ms=3.6,mfc=INK,mec=INK,label=lb) for _,mk,lb in arms]
    h+=[Line2D([],[],marker='o',ls='',ms=3.6,mfc=INK,mec=INK,label='against FR'),Line2D([],[],marker='o',ls='',ms=3.6,mfc='white',mec=INK,mew=0.7,label='against SR'),
        Line2D([],[],marker='',ls='',label='grey: full loss, FR / SR')]
    leg=fig.legend(handles=h,loc='upper center',ncol=6,frameon=False,fontsize=6.3,handletextpad=0.2,columnspacing=1.1,bbox_to_anchor=(0.52,1.06))
    for t in leg.get_texts():
        if t.get_text().startswith('grey'): t.set_color('#777777')
    fig.savefig(OUT+'/fig_lossabl.pdf',bbox_inches='tight',pad_inches=0.02)
    fig.savefig(OUT+'/fig_lossabl.png',dpi=200,bbox_inches='tight',pad_inches=0.02)
    with open(OUT+'/fig_lossabl.values.csv','w',newline='') as f:
        w=csv.writer(f); w.writerow(['quantity','domain','arm','reference','difference_from_full_loss','ci95_low','ci95_high','full_loss_value']); w.writerows(rows)

# ---------------------------------------------------------------- ranking stability
def parse_rank(lab,ncol):
    b=body(lab); i=b.index('Spearman of the ranking'); j=b.index('Overlap of the 10 nearest')
    def rows(seg):
        out=[]
        for row in seg.split('\\\\'):
            row=row.replace('\\addlinespace[2pt]','').replace('\\midrule','').strip()
            c=row.split('&')
            if len(c)!=ncol+1: continue
            if 'multicolumn' in c[0]: continue
            out.append((c[0].strip(),[cell(x) for x in c[1:]]))
        return out
    return rows(b[i:j]),rows(b[j:])
def clean(n):
    n=re.sub(r'\\ours\{([^}]*)\}',r'\1',n); n=n.replace('$^{\\mathrm{in}}$','$^{\\mathrm{in}}$').replace('$^\\S$','$^\\S$').replace('$^\\dagger$','$^\\dagger$')
    return n
def rankstab():
    d_s,d_o=parse_rank('supp:tab:rankstab',4); t_s,t_o=parse_rank('supp:tab:rankstab_xt',6)
    order=[]
    for n,_ in d_s+t_s:
        if n not in order: order.append(n)
    forma=[n for n in order if 'FORMA' in n]; other=[n for n in order if 'FORMA' not in n]
    order=forma+other
    doms=[('HIFI3D','o'),('FaceScape','s'),('FaceVerse','^'),('FaceVerse neutral','D')]
    panels=[('Discretization',dict(d_s),[0,1,2,3],[0,1,2,3]),('Template, common region',dict(t_s),[0,1,2],[0,1,2]),('Template, full patch',dict(t_s),[3,4,5],[0,1,2])]
    fig,axs=plt.subplots(1,3,figsize=(6.9,2.55),sharey=True,gridspec_kw={'wspace':0.07})
    rows=[]
    for ax,(title,dd,cols,dix) in zip(axs,panels):
        for yi,n in enumerate(order):
            if yi%2==0: ax.axhspan(yi-0.5,yi+0.5,color='#f5f5f5',zorder=0,lw=0)
            if n not in dd: continue
            col=BLUE if 'FORMA' in n else INK
            k=len(cols)
            for j,(ci,di) in enumerate(zip(cols,dix)):
                v=dd[n][ci]
                if v is None: continue
                y=yi+(j-(k-1)/2)*0.19
                ax.plot([v[1],v[2]],[y,y],color=col,lw=0.6,zorder=2,solid_capstyle='butt')
                ax.plot(v[0],y,doms[di][1],ms=3.0 if doms[di][1]!='D' else 2.6,mfc=col,mec=col,mew=0.5,zorder=3)
                rows.append([title,re.sub(r'\$[^$]*\$','',clean(n)).strip(),doms[di][0],v[0],v[1],v[2]])
        ax.set_title(title,fontsize=7,pad=3); ax.set_ylim(len(order)-0.5,-0.5)
        ax.set_xlabel('Spearman between the two rankings',labelpad=2); ax.grid(axis='x',color=GRID,lw=0.4,zorder=0); ax.tick_params(axis='x',pad=1.5)
    axs[0].set_yticks(range(len(order))); axs[0].set_yticklabels([clean(n) for n in order])
    for t,n in zip(axs[0].get_yticklabels(),order):
        if 'FORMA' in n: t.set_color(BLUE); t.set_fontweight('bold')
    h=[Line2D([],[],marker=mk,ls='',ms=3.4,mfc=INK,mec=INK,label=d) for d,mk in doms]
    fig.legend(handles=h,loc='upper center',ncol=4,frameon=False,fontsize=6.3,handletextpad=0.2,columnspacing=1.4,bbox_to_anchor=(0.56,1.045))
    fig.savefig(OUT+'/fig_rankstab.pdf',bbox_inches='tight',pad_inches=0.02)
    fig.savefig(OUT+'/fig_rankstab.png',dpi=200,bbox_inches='tight',pad_inches=0.02)
    # CSV: plotted Spearman values and, not plotted, the overlap of the 10 nearest identities
    with open(OUT+'/fig_rankstab.values.csv','w',newline='') as f:
        w=csv.writer(f); w.writerow(['quantity','condition','method','domain','estimate','ci95_low','ci95_high'])
        for r in rows: w.writerow(['spearman_of_ranking']+r)
        for title,src_,cols,dix in [('Discretization',d_o,[0,1,2,3],[0,1,2,3]),('Template, common region',t_o,[0,1,2],[0,1,2]),('Template, full patch',t_o,[3,4,5],[0,1,2])]:
            for n,vals in src_:
                for ci,di in zip(cols,dix):
                    v=vals[ci]
                    if v is None: continue
                    w.writerow(['overlap_top10',title,re.sub(r'\$[^$]*\$','',clean(n)).strip(),doms[di][0],v[0],v[1],v[2]])
lossabl(); rankstab(); print('ok')
