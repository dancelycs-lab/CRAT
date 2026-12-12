"""Reproduce the first pre-specified episode of each benchmark at every sample."""
from pathlib import Path
from dataclasses import replace
import sys
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from plot_results import setup_style, finish, METHODS, COLORS, LABELS
from planar_tracking import reference, filter_result, BACKUP_KP, BACKUP_KV
from anytime_reachability import ReachabilityConfig, candidate_sequences, certify_candidate, nominal_and_fallback_sequences
from plant_utils import step_plant, safety_margin
from boundary_tracking import scenarios
from servo_tracking import ServoConfig, target_at, plant_step, margin, filter_control, sequences
from pendulum_comparison import PendulumConfig, apply_filter, nominal_and_backup, simulate_step

OUT = ROOT / 'results' / 'control_responses'
STYLES = ['--', ':', '-.', (0, (5, 2, 1, 2)), (0, (2, 2)), '-']

def save_case(name, cfg, methods, initial, targets, parameters, disturbances, advance, controller, margin_fn):
    path = OUT / (name + '.npz')
    if path.exists():
        cached = dict(np.load(path))
        if list(cached['methods']) == list(methods):
            return cached
    data = dict(dt=cfg.dt, initial=initial, targets=targets, parameters=parameters, disturbances=disturbances,
                methods=np.array(methods))
    for method in methods:
        state = initial.copy(); xs = [state.copy()]; us=[]; alphas=[]; margins=[margin_fn(state,cfg)]
        memory = {}
        for target, disturbance in zip(targets, disturbances):
            u, alpha = controller(method,state,target,cfg,memory)
            state = advance(state,u,parameters,disturbance,cfg)
            xs.append(state.copy()); us.append(np.atleast_1d(u)); alphas.append(alpha); margins.append(margin_fn(state,cfg))
        for key,value in [('x',xs),('u',us),('alpha',alphas),('margin',margins)]:
            data[method+'_'+key] = np.asarray(value)
        print(name, method, 'minimum margin', min(margins), flush=True)
    OUT.mkdir(parents=True,exist_ok=True); np.savez_compressed(path,**data)
    return data

def planar_controller(method,state,target,cfg,memory):
    nominal,backup=nominal_and_fallback_sequences(state,target,cfg)
    if method=='unfiltered_nominal': return nominal[0],1.
    if method=='backup_only': return backup[0],0.
    if not memory:
        memory['retained']=backup.copy()
    result=filter_result(method,state,target,cfg); alpha=float(result['selected_alpha'])
    if alpha>0:
        sequence=alpha*nominal+(1-alpha)*backup
        memory['retained']=sequence[1:].copy(); u=sequence[0]
    elif memory['retained'].size:
        u=memory['retained'][0]; memory['retained']=memory['retained'][1:]
    else:
        u=np.clip(-BACKUP_KP*state[:2]-BACKUP_KV*state[2:],-cfg.control_limit,cfg.control_limit)
    return u,alpha

def datasets():
    cfg=ReachabilityConfig(); rng=np.random.default_rng(20261125)
    while True:
        x=np.r_[rng.uniform(-.68,.68,2),rng.uniform(-.32,.32,2)]
        p=rng.uniform(cfg.parameter_lower,cfg.parameter_upper)
        w=rng.uniform(-cfg.disturbance,cfg.disturbance,(64,2)); phase=float(rng.uniform(-np.pi,np.pi))
        backup=candidate_sequences(x,reference(0,phase),cfg)[-1][1]
        if certify_candidate(x,backup,'objective',256,cfg,require_terminal=True).status=='safe':break
    planar=save_case('planar',cfg,METHODS,x,np.array([reference(k*cfg.dt,phase) for k in range(64)]),p,w,step_plant,planar_controller,safety_margin)
    x,target,_=scenarios(cfg)[-1]
    p=np.array([cfg.parameter_upper[0],cfg.parameter_upper[1],cfg.parameter_lower[2],cfg.parameter_lower[3],cfg.parameter_upper[4]])
    boundary=save_case('boundary',cfg, METHODS+('unfiltered_nominal','backup_only'),x,np.tile(target,(72,1)),p,np.tile(np.sign(target)*cfg.disturbance,(72,1)),step_plant,planar_controller,safety_margin)
    cfg=replace(ServoConfig(),horizon=16,position_limit=.90,velocity_limit=1.45)
    rng=np.random.default_rng(20261113)
    x=np.r_[rng.uniform(-.52,.52,4),rng.uniform(-.24,.24,4)]
    p=rng.uniform(cfg.parameter_lower,cfg.parameter_upper); w=rng.uniform(-cfg.disturbance,cfg.disturbance,(72,4)); phase=float(rng.uniform(-np.pi,np.pi))
    aliases=dict(zip(METHODS,['uniform','error','constraint','global_transport','fixed_precision','transport']))
    def servo_control(method,state,target,cfg,memory):
        a=filter_control(state,target,aliases[method],32,cfg)['selected_alpha']; n,b,_=sequences(state,target,cfg)
        return (a*n+(1-a)*b)[0],a
    servo=save_case('servo',cfg,tuple(aliases),x,np.array([target_at(k*cfg.dt,phase) for k in range(72)]),p,w,plant_step,servo_control,margin)
    cfg=PendulumConfig(); rng=np.random.default_rng(20261121)
    x=rng.uniform([-.42,-.30],[.42,.30]); p=rng.uniform(cfg.parameter_lower,cfg.parameter_upper)
    w=rng.uniform(-cfg.disturbance,cfg.disturbance,90); target=float(rng.uniform(-.42,.42))
    def pend_control(method,state,target,cfg,memory):
        a=apply_filter(method,state,float(target[0]),cfg)['selected_alpha']; n,b=nominal_and_backup(state,float(target[0]),cfg)
        return float(a*n[0]+(1-a)*b[0]),a
    pend=save_case('pendulum',cfg,METHODS,x,np.full((90,1),target),p,w,simulate_step,pend_control,lambda s,c:min(c.angle_limit-abs(s[0]),c.velocity_limit-abs(s[1])))
    return planar,boundary,servo,pend

def trace(ax,t,y,method,index):
    style=STYLES[METHODS.index(method)] if method in METHODS else ('--' if method=='unfiltered_nominal' else ':')
    ax.plot(t,y,color=COLORS[method],ls=style,lw=1.15,label=LABELS[method])

def decorate(axes):
    for i,ax in enumerate(np.ravel(axes)):
        ax.grid(alpha=.17); ax.set_title('('+chr(97+i)+')',loc='left',fontsize=9)
        ax.set_xlabel('Time (s)')

def response(data,name,n,limit,vlimit,ulimit):
    dt=float(data['dt']); ts=np.arange(len(data['targets'])+1)*dt; tu=ts[:-1]
    fig,axes=plt.subplots(3,2,figsize=(7.1,6.0),layout='constrained')
    for j,m in enumerate(data['methods']):
        x=data[m+'_x']; u=data[m+'_u']; err=np.linalg.norm(x[1:,:n]-data['targets'],axis=1)
        for ax,t,y in [(axes[0,0],ts,x[:,0]),(axes[0,1],ts,x[:,n]),(axes[1,0],tu,u[:,0]),(axes[1,1],ts,data[m+'_margin']), (axes[2,0],ts[1:],err),(axes[2,1],tu,1-data[m+'_alpha'])]:trace(ax,t,y,m,j)
    axes[0,0].plot(tu,data['targets'][:,0],'k--',lw=.9,label='Reference')
    for ax,b in [(axes[0,0],limit),(axes[0,1],vlimit),(axes[1,0],ulimit)]:
        for sign in [-1,1]: ax.axhline(sign*b,color='.35',ls=':',lw=.75)
    axes[1,1].axhline(0,color='k',ls=':',lw=.8)
    labels = ([r'$\theta$ (rad)',r'$\omega$ (rad/s)',r'$u$ (N m)','Minimum state margin',r'$|\theta-r|$ (rad)','Blend intervention']
              if n==1 else [r'$q_1$',r'$v_1$',r'$u_1$','Minimum state margin',r'$\|q-r\|_2$','Blend intervention'])
    for ax,label in zip(axes.flat,labels):ax.set_ylabel(label)
    decorate(axes)
    handles,labels=axes[0,0].get_legend_handles_labels()
    axes[0,1].legend(handles,labels,loc='upper center',ncol=2,fontsize=6.1,
                     framealpha=.95,labelspacing=.15,handlelength=2.4,borderpad=.25)
    finish(fig,name)

def servo_axes(data):
    ts=np.arange(len(data['targets'])+1)*float(data['dt']); tu=ts[:-1]
    fig,axes=plt.subplots(4,2,figsize=(7.1,7.3),layout='constrained')
    for j,m in enumerate(data['methods']):
        for k in range(4):
            trace(axes[k,0],ts,data[m+'_x'][:,k],m,j)
            trace(axes[k,1],tu,data[m+'_u'][:,k],m,j)
    for k in range(4):
        axes[k,0].plot(tu,data['targets'][:,k],'k--',lw=.8,label='Reference')
        axes[k,0].set_ylabel(f'$q_{k+1}$');axes[k,1].set_ylabel(f'$u_{k+1}$')
        for a,b in [(axes[k,0],.9),(axes[k,1],2.4)]:
            for s in [-1,1]:a.axhline(s*b,color='.4',ls=':',lw=.7)
    decorate(axes)
    handles,labels=axes[0,0].get_legend_handles_labels()
    axes[0,1].legend(handles,labels,loc='upper center',ncol=2,fontsize=6.1,labelspacing=.15)
    finish(fig,'Fig7_servo_axes.pdf')

def main():
    setup_style();p,b,s,d=datasets()
    response(p,'Fig8_planar_tracking.pdf',2,1,1.55,2.2)
    response(b,'Fig3_boundary_response.pdf',2,1,1.55,2.2)
    response(s,'Fig4_cross_system.pdf',4,.9,1.45,2.4)
    response(d,'Fig9_pendulum_response.pdf',1,.75,2.8,12)
    servo_axes(s)
    from plot_interruption import interruption_figure
    interruption_figure()


if __name__=='__main__':main()
