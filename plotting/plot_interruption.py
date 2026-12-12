"""Terminal-certified interruption responses."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from plot_results import setup_style, finish

def interruption_figure():
    setup_style()
    data=np.load(Path(__file__).resolve().parents[1]/'results/interruption_and_timing/interruption.npz')
    dt=float(data['dt']); t=np.arange(len(data['budgets']))*dt
    fig,axes=plt.subplots(3,2,figsize=(7.1,5.8),layout='constrained')
    axes[0,0].step(t,data['budgets'],where='post',color='.25')
    for s,label,color,ls in [('constraint_directed','CDRA-Constraint','#d95f02','-.'),
                            ('global_transport','FAGIL-Global','#1b9e77','--'),
                            ('certificate_transport','CRAT (proposed)','#2166ac','-')]:
        x=data[s+'_x'];u=data[s+'_u'];e=np.linalg.norm(x[1:,:2]-data['targets'],axis=1)
        margin=np.minimum(1-np.max(np.abs(x[1:,:2]),axis=1),1.55-np.max(np.abs(x[1:,2:]),axis=1))
        for ax,y in [(axes[0,1],x[1:,0]),(axes[1,0],u[:,0]),(axes[1,1],margin),(axes[2,0],e),(axes[2,1],dt*np.cumsum(e**2))]:
            ax.plot(t+dt,y,color=color,ls=ls,lw=1.15,label=label)
    axes[0,1].plot(t+dt,data['targets'][:,0],'k:',label='Reference',lw=1)
    axes[1,1].axhline(0,color='k',ls=':',lw=.8)
    zero=data['budgets']==0
    starts=np.flatnonzero(zero & ~np.r_[False,zero[:-1]])
    ends=np.flatnonzero(zero & ~np.r_[zero[1:],False])
    for first,last in zip(starts,ends):
        for ax in axes.flat:ax.axvspan(t[first],t[last]+dt,color='.87',alpha=.5,zorder=0,linewidth=0)
    for i,(ax,label) in enumerate(zip(axes.flat,['Available budget','$p_x$','$u_x$','Minimum state margin',r'$\|p-r\|_2$',r'$\int\|p-r\|_2^2\,dt$'])):
        ax.set_ylabel(label);ax.set_xlabel('Time (s)');ax.set_title('('+chr(97+i)+')',loc='left');ax.grid(alpha=.15)
    axes[2,1].legend(loc='upper left',fontsize=6.7,framealpha=.95)
    axes[0,1].legend(handles=[axes[0,1].lines[-1]],loc='upper right',fontsize=6.7)
    finish(fig,'Fig10_interruption.pdf')

if __name__=='__main__':interruption_figure()
