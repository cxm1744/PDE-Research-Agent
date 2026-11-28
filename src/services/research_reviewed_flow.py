"""Local staggered-grid projection and compressible finite volume solvers."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import splu


@dataclass
class Stencil:
    indices: np.ndarray
    neighbors: list
    hx: float
    hy: float

    @classmethod
    def create(cls, active, support, hx, hy, period_x, outlet, normal_x):
        j, i = np.nonzero(active)
        here = np.ravel_multi_index((j,i), active.shape)
        neighbors = []
        for dj, di in ((0,-1),(0,1),(-1,0),(1,0)):
            y, x = j+dj, i+di
            if period_x:
                x = x % period_x
            outside = (y<0)|(y>=active.shape[0])|(x<0)|(x>=active.shape[1])
            yy, xx = y.clip(0,active.shape[0]-1), x.clip(0,active.shape[1]-1)
            neumann = outlet & (di==1) & (x>=active.shape[1]-int(normal_x))
            ghost = outside | ~support[yy,xx] | neumann
            target = np.where(ghost,here,np.ravel_multi_index((yy,xx),active.shape))
            reflected = ghost & ~neumann
            neighbors.append((target,np.where(reflected,-1.,1.)))
        return cls(here,neighbors,hx,hy)

    def differences(self, field):
        flat=field.ravel()
        left,right,lower,upper=(flat[n]*s for n,s in self.neighbors)
        here=flat[self.indices]
        return (here-left)/self.hx,(right-here)/self.hx,(here-lower)/self.hy,(upper-here)/self.hy

    def matrix(self, size):
        n=len(self.indices)
        positions=np.full(size,-1)
        positions[self.indices]=np.arange(n)
        rows=[np.arange(n)]
        cols=[np.arange(n)]
        vals=[np.full(n,-2/self.hx**2-2/self.hy**2)]
        for (targets, signs), step in zip(self.neighbors,(self.hx,self.hx,self.hy,self.hy)):
            eligible=positions[targets]>=0
            rows.append(np.where(eligible)[0])
            cols.append(positions[targets[eligible]])
            vals.append(signs[eligible]/step**2)
        return coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(n,n)).tocsc()


class Projection:
    """交错网格投影：速度在单元面，压力在单元中心。"""
    def __init__(self, mask, hx, hy, periodic_x, periodic_y, pressure_outlet):
        self.mask, self.hx, self.hy = mask, hx, hy
        self.px, self.py, self.outlet = periodic_x, periodic_y, pressure_outlet
        self.ny,self.nx=mask.shape
        self.uf=np.zeros((self.ny,self.nx+1),dtype=bool)
        self.vf=np.zeros((self.ny+1,self.nx),dtype=bool)
        self.uf[:,1:-1]=mask[:,:-1]&mask[:,1:]
        self.vf[1:-1]=mask[:-1]&mask[1:]
        if periodic_x:
            self.uf[:,0]=mask[:,-1]&mask[:,0]
        if periodic_y:
            self.vf[0]=mask[-1]&mask[0]
        self.us=self.uf.copy()
        self.us[:,:-1]|=mask
        self.us[:,1:]|=mask
        self.vs=self.vf.copy()
        self.vs[:-1]|=mask
        self.vs[1:]|=mask
        # Add the pressure-outlet face as a pressure-correctable flux.
        ids=np.full(mask.shape,-1)
        ids[mask]=np.arange(mask.sum())
        rows=[]; cols=[]; vals=[]
        for dj,di,h in ((0,-1,hx),(0,1,hx),(-1,0,hy),(1,0,hy)):
            j,i=np.nonzero(mask)
            y,x=j+dj,i+di
            if periodic_x: x=x%self.nx
            if periodic_y: y=y%self.ny
            inside=(y>=0)&(y<self.ny)&(x>=0)&(x<self.nx)
            neighbor=ids[y.clip(0,self.ny-1),x.clip(0,self.nx-1)]
            ok=inside&(neighbor>=0)
            row=ids[j,i]
            rows.extend((row[ok],row[ok]))
            cols.extend((row[ok],neighbor[ok]))
            vals.extend((np.full(ok.sum(),1/h**2),np.full(ok.sum(),-1/h**2)))
            if pressure_outlet and di==1:
                out=x==self.nx
                rows.append(row[out]); cols.append(row[out]); vals.append(np.full(out.sum(),2/h**2))
        mat=coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),
                       shape=(mask.sum(),mask.sum())).tocsc()
        self.factor=splu(mat if pressure_outlet else mat[1:,1:])

    def divergence(self,u,v):
        return (u[:,1:]-u[:,:-1])/self.hx+(v[1:]-v[:-1])/self.hy

    def project(self,u,v,dt):
        # 矩阵表示负拉普拉斯，右端是负散度；压力修正后检查速度散度。
        rhs=-self.divergence(u,v)[self.mask]/dt
        if not self.outlet:
            # 周期/封闭域的压力只差一个常数；有定压出口时不另加零均值。
            if abs(rhs.sum())>1e-10*max(1.,np.abs(rhs).sum()):
                raise ValueError("封闭或周期域的预测通量不相容。")
            rhs-=rhs.mean()
        p=np.zeros(self.mask.shape)
        value=self.factor.solve(rhs) if self.outlet else np.r_[0.,self.factor.solve(rhs[1:])]
        p[self.mask]=value if self.outlet else value-value.mean()
        u[:,1:-1]-=dt/self.hx*(p[:,1:]-p[:,:-1])*self.uf[:,1:-1]
        v[1:-1]-=dt/self.hy*(p[1:]-p[:-1])*self.vf[1:-1]
        if self.px:
            u[:,0]-=dt/self.hx*(p[:,0]-p[:,-1])*self.uf[:,0]
            u[:,-1]=u[:,0]
        if self.py:
            v[0]-=dt/self.hy*(p[0]-p[-1])*self.vf[0]
            v[-1]=v[0]
        if self.outlet:
            u[:,-1]+=2*dt/self.hx*p[:,-1]*self.mask[:,-1]
        return p


def cell_velocity(u,v):
    return np.stack(((u[:,:-1]+u[:,1:])*.5,(v[:-1]+v[1:])*.5))


def _transport_temperature(t,u,v,dx,dy,diff,left,right):
    ext=np.pad(t,((0,0),(1,1)),mode="edge")
    ext[:,0]=2*left-t[:,0]
    ext[:,-1]=2*right-t[:,-1]
    e,f=ext[:,:-1],ext[:,1:]
    flux_x=u*np.where(u>=0,e,f)-diff*(f-e)/dx
    ext=np.pad(t,((1,1),(0,0)),mode="edge")
    e,f=ext[:-1],ext[1:]
    flux_y=v*np.where(v>=0,e,f)-diff*(f-e)/dy
    return -((flux_x[:,1:]-flux_x[:,:-1])/dx+(flux_y[1:]-flux_y[:-1])/dy)


def incompressible(c, scale=1, time_scale=1):
    nx,ny=(n*scale for n in c["grid"])
    lx,ly=c["size"]
    hx,hy=lx/nx,ly/ny
    dt=c["dt"]/time_scale
    steps=round(c["end"]/dt)
    assert math.isclose(steps*dt,c["end"],abs_tol=1e-13)
    xx=(np.arange(nx)+.5)*hx
    yy=(np.arange(ny)+.5)*hy
    mask=np.ones((ny,nx),dtype=bool)
    if "step" in c:
        sx,sy=c["step"]
        mask&=~((xx[None,:]<sx)&(yy[:,None]<sy))
    px,py=c["periodic"]
    outlet="step" in c
    # For y-periodic advection/diffusion wrap the rows of the original
    # arrays, skipping the duplicated y face for the vertical velocity.
    def make_stencil(active,support,vertical):
        s=Stencil.create(active,support,hx,hy,nx if px else 0,outlet,not vertical)
        if py:
            j,i=np.nonzero(active)
            for k,shift in ((2,-1),(3,1)):
                s.neighbors[k]=(np.ravel_multi_index(((j+shift)%ny,i),active.shape),np.ones(len(i)))
        return s
    g=Projection(mask,hx,hy,px,py,outlet)
    su=make_stencil(g.uf,g.us,False)
    sv=make_stencil(g.vf,g.vs,True)
    u=np.zeros(g.uf.shape)
    v=np.zeros(g.vf.shape)
    pressure=np.zeros(mask.shape)
    nu=c["viscosity"]
    force=c.get("force",[0,0])
    temp=np.full(mask.shape,c["thermal"]["initial"]) if "thermal" in c else None
    if c["initial"]=="parabolic":
        u[:]=c.get("parabolic_scale",1.)*yy[:,None]*(ly-yy[:,None])
    elif c["initial"]=="uniform":
        u[:],v[:]=c["velocity_initial"]
    inlet=np.zeros(ny)
    if outlet:
        a,b,coeff=c["inlet"]
        inlet=np.where((yy>a)&(yy<b),coeff*(yy-a)*(b-yy),0.)

    implicit=c["diffusion"]=="implicit"
    matrices=[s.matrix(f.size) for s,f in ((su,u),(sv,v))] if implicit else [None,None]
    factors=[splu(eye(k.shape[0],format="csc")-dt*nu*k) if k is not None else None for k in matrices]
    max_div=0.; max_cfl=0.; max_flux_gap=0.; max_boundary=0.
    history=[]
    intervals=round(c.get("write_every",1)*time_scale)

    def fields():
        state={"velocity":cell_velocity(u,v),"pressure":pressure.copy()}
        if temp is not None:
            state["temperature"]=temp.copy()
        return state

    snapshots={}
    def record(step):
        uv=cell_velocity(u,v)
        entry={"t":step*dt,"energy":float(.5*hx*hy*np.sum(uv[:,mask]**2))}
        if temp is not None:
            entry["temperature_l2"]=float(np.sqrt(hx*hy*np.sum(temp**2)))
        history.append(entry)
        if step==steps or ("write_every" in c and step%intervals==0):
            snapshots[step]=fields()
    record(0)
    for step in range(1,steps+1):
        if outlet:
            u[:,0]=inlet
        uc,vc=cell_velocity(u,v)
        cross_u=np.empty_like(u)
        cross_u[:,1:-1]=.5*(vc[:,:-1]+vc[:,1:])
        cross_u[:,0]=.5*(vc[:,-1]+vc[:,0]) if px else 0.
        cross_u[:,-1]=cross_u[:,0] if px else (vc[:,-1] if outlet else 0.)
        cross_v=np.empty_like(v)
        cross_v[1:-1]=.5*(uc[:-1]+uc[1:])
        cross_v[0]=.5*(uc[-1]+uc[0]) if py else 0.
        cross_v[-1]=cross_v[0] if py else 0.
        cfl=dt*(np.max(np.abs(u))/hx+np.max(np.abs(v))/hy)
        max_cfl=max(max_cfl,float(cfl))
        diff=c.get("thermal",{}).get("diffusivity",nu)
        if cfl>.9 or ((not implicit or temp is not None) and
                      cfl+2*dt*max(diff,nu)*(hx**-2+hy**-2)>1.):
            raise ValueError(f"显式步长检查未通过：第 {step} 步，CFL={cfl:g}。")
        if temp is not None:
            tparam=c["thermal"]
            temp+=dt*_transport_temperature(temp,u,v,hx,hy,diff,tparam["left"],tparam["right"])
        for axis,(field,stencil,a,b) in enumerate(((u,su,u,cross_u),(v,sv,cross_v,v))):
            bm,bp,dm,dp=stencil.differences(field)
            idx=stencil.indices
            av,bv=a.ravel()[idx],b.ravel()[idx]
            if c["advection"]=="upwind":
                conv=av*np.where(av>=0,bm,bp)+bv*np.where(bv>=0,dm,dp)
            else:
                conv=.5*(av*(bm+bp)+bv*(dm+dp))
            lap=(bp-bm)/hx+(dp-dm)/hy
            rhs=field.ravel()[idx]+dt*(force[axis]-conv)
            if temp is not None and axis==1:
                f=np.zeros_like(v)
                f[1:-1]=tparam["buoyancy"]*(.5*(temp[:-1]+temp[1:])-tparam["reference"])
                rhs+=dt*f.ravel()[idx]
            if implicit:
                k=matrices[axis]
                field.ravel()[idx]=factors[axis].solve(rhs+dt*nu*(lap-k@field.ravel()[idx]))
            else:
                field.ravel()[idx]=rhs+dt*nu*lap
        if px: u[:,-1]=u[:,0]
        if py: v[-1]=v[0]
        if outlet:
            u[:,0]=inlet
            u[:,-1]=u[:,-2]  # zero-gradient extrapolation for momentum prediction.
        pressure=g.project(u,v,dt)
        div=np.max(np.abs(g.divergence(u,v)[mask]))
        gap=np.abs(hy*(u[:,-1].sum()-u[:,0].sum())+hx*(v[-1].sum()-v[0].sum()))
        max_div=max(max_div,float(div))
        max_flux_gap=max(max_flux_gap,float(gap))
        if outlet:
            error=np.max(np.abs(u[:,0]-inlet))
        else:
            error=np.max(np.abs(u[:,0]-u[:,-1])) if px else np.max(np.abs(u[:,[0,-1]]))
        error=max(error,np.max(np.abs(v[0]-v[-1])) if py else np.max(np.abs(v[[0,-1]])))
        max_boundary=max(max_boundary,float(error))
        if not all(np.isfinite(z).all() for z in ([u,v,pressure]+([temp] if temp is not None else []))):
            raise ValueError("流场含非有限值。")
        record(step)
    return {"fields":fields(),"x":xx,"y":yy,"mask":mask,"history":history,"snapshots":snapshots,
            "diagnostics":{"max_divergence":max_div,"max_net_boundary_flux":max_flux_gap,
                           "max_prescribed_normal_velocity_error":max_boundary,"max_cfl":max_cfl,
                           "pressure_mean":float(pressure[mask].mean()),
                           **({"temperature_min":float(temp.min()),"temperature_max":float(temp.max())} if temp is not None else {})}}


def primitive(q,gamma):
    rho=q[0]
    if not np.isfinite(q).all() or np.min(rho)<=0:
        raise ValueError("激波管密度或守恒量未通过检查。")
    u,v=q[1:3]/rho
    p=(gamma-1)*(q[3]-.5*rho*(u*u+v*v))
    if np.min(p)<=0:
        raise ValueError("激波管压力非正。")
    return np.stack((rho,u,v,p))


def hllc(ql,qr,left,right,gamma,normal):
    """用左右状态和中间接触波计算面通量；normal 指面法向的坐标轴。"""
    n=1 if normal==0 else 2
    l,r=left[n],right[n]
    al,ar=np.sqrt(gamma*left[3]/left[0]),np.sqrt(gamma*right[3]/right[0])
    sl,sr=np.minimum(l-al,r-ar),np.maximum(l+al,r+ar)
    kl,kr=left[0]*(sl-l),right[0]*(sr-r)
    mid=(right[3]-left[3]+kl*l-kr*r)/(kl-kr)
    fl,fr=ql*l,qr*r
    fl[n]+=left[3]; fr[n]+=right[3]
    fl[3]+=left[3]*l; fr[3]+=right[3]*r
    def star(q,w,s):
        vel=w[n]
        rho=w[0]*(s-vel)/(s-mid)
        z=np.empty_like(q)
        z[0]=rho
        z[1:3]=rho*w[1:3]
        z[n]=rho*mid
        z[3]=rho*(q[3]/w[0]+(mid-vel)*(mid+w[3]/(w[0]*(s-vel))))
        return z
    return np.where(sl>=0,fl,np.where(mid>=0,fl+sl*(star(ql,left,sl)-ql),
                    np.where(sr>0,fr+sr*(star(qr,right,sr)-qr),fr)))


def _euler_flux_wall_pad(q):
    ext=np.pad(q,((0,0),(0,0),(1,1)),mode="edge")
    ext[1:3,:,[0,-1]]*=-1.
    return ext


def compressible(c, scale=1, time_scale=1):
    nx,ny=(n*scale for n in c["grid"])
    lx,ly=c["size"]
    dx,dy=lx/nx,ly/ny
    dt=c["dt"]/time_scale
    end=c["end"]
    steps=round(end/dt)
    assert math.isclose(steps*dt,end,abs_tol=1e-13)
    x,y=(np.arange(nx)+.5)*dx,(np.arange(ny)+.5)*dy
    gamma,R,mu,k=(c[key] for key in ("gamma","gas_constant","viscosity","conductivity"))
    wl,wr=np.array(c["left"]),np.array(c["right"])
    w=np.broadcast_to(np.where(x[None,None,:]<c["split"],wl[:,None,None],wr[:,None,None]),(4,ny,nx))
    def conservative(w):
        rho,u,v,p=w
        return np.stack((rho,rho*u,rho*v,p/(gamma-1)+.5*rho*(u*u+v*v)))
    q=conservative(w)
    cv=R/(gamma-1)
    def rhs(q):
        w=primitive(q,gamma)
        qex=_euler_flux_wall_pad(q)
        wex=primitive(qex,gamma)
        fx=hllc(qex[:,:,:-1],qex[:,:,1:],wex[:,:,:-1],wex[:,:,1:],gamma,0)
        fy=hllc(q,np.roll(q,-1,axis=1),w,np.roll(w,-1,axis=1),gamma,1)
        # Enforce impermeable, stationary, adiabatic wall fluxes exactly.
        fx[[0,2,3],:,0]=0.
        fx[[0,2,3],:,-1]=0.
        u,v=wex[1:3]
        T=wex[3]/(R*wex[0])
        def ddy(a):
            return (np.roll(a,-1,axis=0)-np.roll(a,1,axis=0))/(2*dy)
        def d_x(a):
            return (a[:,1:]-a[:,:-1])/dx
        def avg_x(a):
            return .5*(a[:,1:]+a[:,:-1])
        ux,vx=d_x(u),d_x(v)
        uy,vy=avg_x(ddy(u)),avg_x(ddy(v))
        xx=mu*(2*ux-2/3*(ux+vy)); xy=mu*(uy+vx)
        fx[1]-=xx; fx[2]-=xy
        fx[3]-=avg_x(u)*xx+avg_x(v)*xy+k*d_x(T)
        def avg_y(a):
            return .5*(a+np.roll(a,-1,axis=0))
        def d_y(a):
            return (np.roll(a,-1,axis=0)-a)/dy
        ux=avg_y((u[:,2:]-u[:,:-2])/(2*dx))
        vx=avg_y((v[:,2:]-v[:,:-2])/(2*dx))
        uy,vy=d_y(w[1]),d_y(w[2])
        xy=mu*(uy+vx); yy=mu*(2*vy-2/3*(ux+vy))
        fy[1]-=xy; fy[2]-=yy
        fy[3]-=avg_y(w[1])*xy+avg_y(w[2])*yy+k*d_y(w[3]/(R*w[0]))
        return -((fx[:,:,1:]-fx[:,:,:-1])/dx+(fy-np.roll(fy,1,axis=1))/dy)
    area=dx*dy
    history=[]
    max_cfl=0.; max_diff=0.; min_rho=float("inf"); min_p=float("inf")
    def record(step,w):
        rho,u,v,p=w
        history.append({"t":step*dt,"energy":float(.5*area*np.sum(rho*(u*u+v*v))),
                        "mass":float(area*q[0].sum()),"total_energy":float(area*q[3].sum())})
    record(0,w)
    for step in range(1,steps+1):
        w=primitive(q,gamma)
        speed=np.sqrt(gamma*w[3]/w[0])
        cfl=dt*(np.max(np.abs(w[1])+speed)/dx+np.max(np.abs(w[2])+speed)/dy)
        diffusion=2*dt*max(4*mu/3,k/cv)/w[0].min()*(dx**-2+dy**-2)
        max_cfl,max_diff=max(max_cfl,float(cfl)),max(max_diff,float(diffusion))
        if cfl+diffusion>1.:
            raise ValueError(f"激波管显式步长检查未通过：第 {step} 步，对流及扩散指标之和 {cfl+diffusion:g}。")
        s1=q+dt*rhs(q)
        s2=.75*q+.25*(s1+dt*rhs(s1))
        q=(q+2*(s2+dt*rhs(s2)))/3
        w=primitive(q,gamma)
        min_rho,min_p=min(min_rho,float(w[0].min())),min(min_p,float(w[3].min()))
        record(step,w)
    fields={"velocity":w[1:3],"density":w[0],"pressure":w[3],"temperature":w[3]/(R*w[0])}
    return {"fields":fields,"x":x,"y":y,"mask":np.ones((ny,nx),bool),"history":history,"snapshots":{},
            "diagnostics":{"max_cfl":max_cfl,"max_diffusion_number":max_diff,"min_density":min_rho,"min_pressure":min_p,
                           "relative_mass_drift":max(abs(row["mass"]/history[0]["mass"]-1) for row in history),
                           "relative_total_energy_drift":max(abs(row["total_energy"]/history[0]["total_energy"]-1) for row in history)}}
