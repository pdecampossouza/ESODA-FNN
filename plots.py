"""Deterministic plots for the ESODA-FNN educational repository."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from operators import NEURONS,fuzzy_neuron
from activations import ACTIVATIONS,activate

plt.rcParams.update({'figure.dpi':125,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':False,'axes.titleweight':'bold','figure.facecolor':'white','savefig.bbox':'tight'})
BLUE='#2563a6';TEAL='#138577';ORANGE='#c67530';PURPLE='#8055ad';GRAY='#8593a2'

def _save(fig,out,name):
    fig.tight_layout();fig.savefig(Path(out)/name,dpi=160,bbox_inches='tight');plt.close(fig)

def architecture_plot(r,out):
    m=r['model'];grid=np.array([[next(k['accuracy'] for k in m.search_results if k['neuron']==n and k['activation']==a) for a in ACTIVATIONS] for n in NEURONS]);cnt=np.array([[next(k['draws'] for k in m.search_results if k['neuron']==n and k['activation']==a) for a in ACTIVATIONS] for n in NEURONS]);fig,ax=plt.subplots(figsize=(9.4,4.2));vmin=max(0,float(grid.min()*100)-2);im=ax.imshow(grid*100,vmin=vmin,vmax=100,cmap='YlGnBu',aspect='auto');ax.set_xticks(range(6),['Linear','Sigmoid','RAF','ReLU','Leaky ReLU','ELU']);ax.set_yticks(range(4),NEURONS);ax.set_xlabel('Output activation');ax.set_ylabel('Fuzzy logical neuron');ax.set_title(f'{r["dataset"].title()} | architecture candidates (warm-up only)',loc='left',pad=14)
    for i in range(4):
        for j in range(6):
            c='white' if (grid[i,j]*100-vmin)/max(100-vmin,1)>.55 else '#142e45';ax.text(j,i-.11,f'{grid[i,j]*100:.1f}%',ha='center',va='center',color=c,weight='bold',fontsize=12);ax.text(j,i+.21,f'{cnt[i,j]} draw'+('s' if cnt[i,j]!=1 else ''),ha='center',va='center',color=c,fontsize=8)
    i,j=NEURONS.index(m.neuron),ACTIVATIONS.index(m.activation);ax.add_patch(Rectangle((j-.48,i-.48),.96,.96,fill=False,lw=3,edgecolor='#f59e0b'));fig.colorbar(im,ax=ax,label='Training accuracy (%)',shrink=.8);fig.text(.1,.01,'Amber outline = selected sampled pair; zero draws = diagnostic only. Ties use first sampled candidate.',fontsize=9,color='#475569');fig.subplots_adjust(bottom=.18);fig.savefig(Path(out)/'architecture_grid.png',dpi=180,bbox_inches='tight');plt.close(fig)

def generate(r,out):
    out=Path(out);m=r['model'];h=r['history'];X=r['X'];y=r['y'];t=np.array([v['t'] for v in h]);w=r['warmup'];start,end=r['start'],r['end'];s0,s1=r['snapshots'][0],r['snapshots'][-1]
    architecture_plot(r,out)
    fig,ax=plt.subplots(figsize=(9,4));ax.plot([k['trial'] for k in m.draws],[100*k['accuracy'] for k in m.draws],marker='o',ms=4,color=BLUE,label='Candidate warm-up accuracy');ax.plot([k['trial'] for k in m.draws],100*np.maximum.accumulate([k['accuracy'] for k in m.draws]),color=TEAL,lw=2,label='Best so far');ax.set(xlabel='Trial',ylabel='Training accuracy (%)',title='Stochastic architecture selection');ax.legend();ax.grid(alpha=.15);_save(fig,out,'stochastic_search.png')
    fig,ax=plt.subplots(figsize=(9,4));b=m.bolasso_report;freq=[x['frequency'] for x in b];ax.bar(range(len(b)),freq,color=[TEAL if x['selected'] else GRAY for x in b]);ax.axhline(m.consensus,color=ORANGE,ls='--',label=f'Consensus = {m.consensus:.0%}');ax.set_xticks(range(len(b)),[f'R{x["rule_id"]}' for x in b],rotation=45);ax.set(ylim=(0,1.08),ylabel='Bootstrap selection frequency',title=f'Bolasso | {sum(x["selected"] for x in b)} of {len(b)} initial neurons retained');ax.legend();_save(fig,out,'bolasso.png')
    def shade(ax):
        if start<len(X):
            if start==end:ax.axvline(start+1,color=ORANGE,ls='--',alpha=.6)
            else:ax.axvspan(start+1,end+1,color=ORANGE,alpha=.12,label='Drift interval')
    fig,ax=plt.subplots(figsize=(9,4.5));shade(ax);ax.plot(t,100*np.array([k['accuracy'] for k in h]),lw=2,color=TEAL,label='Evolving cumulative');ax.plot(t,100*np.array([k['static_accuracy'] for k in h]),lw=2,color=GRAY,label='Frozen cumulative');ax.plot(t,100*np.array([k['rolling_accuracy'] for k in h]),lw=1,alpha=.75,color=BLUE,label='Evolving rolling (75)');ax.set(xlabel='Stream sample',ylabel='Accuracy (%)',ylim=(0,102),title=f'{r["dataset"].title()} | prequential prediction performance');ax.grid(alpha=.15);ax.legend(loc='lower left',ncol=2);_save(fig,out,'accuracy.png')
    fig,ax=plt.subplots(figsize=(9,4));shade(ax);ax.step(t,[k['clouds'] for k in h],color=GRAY,label='SODA clouds',where='post');ax.step(t,[k['rules'] for k in h],color=TEAL,label='Active neurons',where='post');ax.set(xlabel='Stream sample',ylabel='Count',title='Structural evolution after offline Bolasso');ax.legend();ax.grid(alpha=.15);_save(fig,out,'rule_count.png')
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),sharex=True,sharey=True);colors=np.where(y==1,ORANGE,BLUE)
    for ax,s,sel,title in [(axes[0],s0,slice(0,w),'Initial warm-up'),(axes[1],s1,slice(-w,None),'Final stream window')]:
        ax.scatter(X[sel,0],X[sel,1],c=colors[sel],s=13,alpha=.4,edgecolors='none');C=np.array([v['center'] for v in s['rules']]);ax.scatter(C[:,0],C[:,1],s=68,c='black',marker='x',label='Active centers');ax.set(title=title,xlabel='x1');ax.set_aspect('equal',adjustable='box')
    axes[0].set_ylabel('x2');axes[0].legend(loc='upper left',fontsize=8);fig.suptitle('SODA-derived fuzzy rule geometry | class colors and active centers');_save(fig,out,'soda_geometry.png')
    fig,axes=plt.subplots(1,2,figsize=(10,4.2),sharey=True)
    for ax,s,title in [(axes[0],s0,'Before evolution'),(axes[1],s1,'After evolution')]:
        grid=np.linspace(X[:,0].min()-.3,X[:,0].max()+.3,300)
        for rr in s['rules']:ax.plot(grid,np.exp(-.5*((grid-rr['center'][0])/rr['sigma'][0])**2),lw=1.5,color=plt.cm.tab20(rr['id']%20),alpha=.85)
        ax.set(title=title,xlabel='x1',ylim=(0,1.05));ax.grid(alpha=.12)
    axes[0].set_ylabel('Membership degree');fig.suptitle('Evolution of Gaussian membership functions');_save(fig,out,'memberships.png')
    fig,ax=plt.subplots(figsize=(9,4));shade(ax);ax.plot(t,[k['max_rule_change'] for k in h],color=PURPLE,lw=1);ax.set(xlabel='Stream sample',ylabel='Max. change across surviving rules',ylim=(0,1.03),title='Geometric rule change (Eqs. 47–50)');ax.grid(alpha=.15);_save(fig,out,'rule_change.png')
    persistent=sorted(set(rr['id'] for rr in s0['rules'])&set(rr['id'] for rr in s1['rules']));fig,ax=plt.subplots(figsize=(9,4))
    for i in persistent[:8]:
        vals=[next((rr['coefficient'] for rr in s['rules'] if rr['id']==i),np.nan) for s in r['snapshots']];ax.plot([s['t'] for s in r['snapshots']],vals,label=f'R{i}',lw=1.4)
    shade(ax);ax.axhline(0,color=GRAY,lw=.8);ax.set(xlabel='Stream sample',ylabel='Signed consequent coefficient',title='Persistent rule consequent trajectories');ax.legend(ncol=4,fontsize=8);_save(fig,out,'persistent_rules.png')
    e=r['local'];v=np.r_[e['bias'],e['contributions']];labels=['Bias']+[f'R{i}' for i in e['ids']];order=np.argsort(np.abs(v))[-min(12,len(v)):];fig,ax=plt.subplots(figsize=(8,4.7));ax.barh(np.array(labels)[order],v[order],color=np.where(v[order]>0,TEAL,ORANGE));ax.axvline(0,color=GRAY,lw=.8);ax.set(xlabel='Contribution to latent linear score',title=f'Last pre-update explanation | latent score = {e["latent_score"]:.3f}');fig.text(.12,.015,f'Output: {e["activation"]} = {e["activated_output"]:.4f}; prediction = {e["prediction"]:+d}. Plot shows up to 12 largest terms.',fontsize=9);fig.subplots_adjust(bottom=.18);fig.savefig(out/'local_explanation.png',dpi=160,bbox_inches='tight');plt.close(fig)
    # Four neuron surfaces with common weights and fixed g, independent of data.
    a=np.linspace(0,1,80);xx,yy=np.meshgrid(a,a);A=np.stack([xx,yy],axis=-1);fig,axes=plt.subplots(1,4,figsize=(11,3.2),sharex=True,sharey=True)
    for ax,k in zip(axes,NEURONS):
        z=fuzzy_neuron(A,np.array([.7,.85]),.45,k);im=ax.contourf(xx,yy,z,levels=np.linspace(0,1,21),cmap='viridis');ax.set(title=k,xlabel='a1');ax.set_aspect('equal')
    axes[0].set_ylabel('a2');fig.colorbar(im,ax=axes.ravel().tolist(),label='Fuzzy activation',shrink=.73);fig.suptitle('Four fuzzy neuron responses | w = (0.70, 0.85), g = 0.45');fig.savefig(out/'neuron_surfaces.png',dpi=160,bbox_inches='tight');plt.close(fig)

    # Compare pre-pruning candidate boundaries on the same initial SODA geometry.
    initial=r['static'];warm=X[:w];yy=y[:w];ids=initial.initial_ids
    gx,gy=np.meshgrid(np.linspace(warm[:,0].min()-.3,warm[:,0].max()+.3,160),np.linspace(warm[:,1].min()-.3,warm[:,1].max()+.3,160));pts=np.c_[gx.ravel(),gy.ravel()]
    fig,axes=plt.subplots(2,2,figsize=(8.8,7.3),sharex=True,sharey=True)
    for ax,k in zip(axes.ravel(),NEURONS):
        Z=initial._z(warm,ids,k);v=np.linalg.pinv(Z,rcond=1e-8)@yy;score=(initial._z(pts,ids,k)@v).reshape(gx.shape);acc=np.mean(np.where(Z@v>0,1,-1)==yy)
        ax.contourf(gx,gy,score>0,levels=[-.5,.5,1.5],colors=['#d9e8f7','#f9e3cd'],alpha=.85);ax.contour(gx,gy,score,levels=[0],colors='#334155',linewidths=1.2);ax.scatter(warm[:,0],warm[:,1],c=np.where(yy==1,ORANGE,BLUE),s=10,alpha=.7,edgecolors='none');ax.set_title(f'{k}  |  {acc:.1%} warm-up'+('  (selected)' if k==initial.neuron else ''),loc='left');ax.set_aspect('equal',adjustable='box')
    for ax in axes[-1]:ax.set_xlabel('x1')
    for ax in axes[:,0]:ax.set_ylabel('x2')
    fig.suptitle('Four candidate fuzzy architectures | identical warm-up and SODA clouds',fontsize=12,weight='bold');_save(fig,out,'candidate_boundaries.png')
