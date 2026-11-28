"""原题流动条件解析；本模块不生成方案，也不启动求解器。"""

import math
import re


N=r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
I=r"[1-9]\d{0,4}"
BOX=rf"\[0,(?P<lx>{N})\]×\[0,(?P<ly>{N})\]"
GRID=rf"(?P<nx>{I})×(?P<ny>{I})"
DT=rf"dt=(?P<dt>{N})"
END=rf"(?P<end>{N})"
VISC=rf"nu=(?P<nu>{N})"
GAUGE=r"(?:压强取|压力取?)零均值"
CASE_PATTERNS = {
    "forced_periodic": (
        rf"二维域{BOX}，均为周期边界。不可压NS，{VISC}，{GAUGE}，"
        rf"速度初值为常量\((?P<u>{N}),(?P<v>{N})\)，每个点持续受体力\((?P<fx>{N}),(?P<fy>{N})\)。"
        rf"(?:注意保留体力。)?{GRID}，{DT}，终止于{END}秒，(?P<save>{I})步存一次"
    ),
    "forced_channel": (
        rf"二维不可压(?:Navier[–-]Stokes|NS)，在{BOX}，x周期，上下壁均静止无滑移，{VISC}，{GAUGE}。"
        rf"整个区域恒定外力为\((?P<fx>{N}),(?P<fy>{N})\)，不能忽略；"
        rf"初态u=(?:(?P<amp>{N})\*)?y\*\((?P<wall>{N})-y\)，v=0。"
        rf"t=0到{END}，{DT}，{GRID}网格(?:；给终时刻速度和解析对照)?"
    ),
    "backward_step": (
        rf"二维瞬态不可压NS，{VISC}，无外力。区域是{BOX}去掉\[0,(?P<sx>{N})\]×\[0,(?P<sy>{N})\]的台阶实体。"
        rf"左侧y∈\((?P<ylo>{N}),(?P<yhi>{N})\)入口沿x给(?P<amp>{N})\*\(y-(?P<alo>{N})\)"
        rf"\*\((?P<ahi>{N})-y\)，横向0；右侧出口表压0、速度零法向梯度；"
        rf"其余固壁静止无滑移，壁面和入口压力零法向梯度。内部初速和作初猜的压强为零。"
        rf"目标网格步长(?P<h>{N})，{DT}，终止{END}"
    ),
    "boussinesq": (
        rf"二维(?:\[0,(?P<square>{N})\]\^2|{BOX})做Boussinesq自然对流："
        rf"不可压动量带向上的浮力(?P<beta>{N})\*\(T-(?P<tr>{N})\)，温度满足随流对流扩散；"
        rf"{VISC}、热扩散率(?P<alpha>{N})。四壁无滑移，左壁T=(?P<tl>{N})、右壁T=(?P<tu>{N})、"
        rf"上下绝热；{GAUGE}。初始流体静止，内部T=(?P<ti>{N})，压力初猜为零。{GRID}，{DT}，算到{END}"
    ),
    "compressible": (
        rf"做二维可压黏性、导热激波管：理想气体全能量方程，γ=(?P<gamma>{N})、R=(?P<gas>{N})、"
        rf"动力黏度(?P<nu>{N})、热导率(?P<k>{N})，无外力。取{BOX}，x两端静止无滑移绝热，y周期。"
        rf"初始x<(?P<split>{N})时\(ρ,p,u,v\)=\((?P<rl>{N}),(?P<pl>{N}),(?P<ul>{N}),(?P<vl>{N})\)，"
        rf"另一边\((?P<rr>{N}),(?P<pr>{N}),(?P<ur>{N}),(?P<vr>{N})\)，温度由状态方程给定。"
        rf"{GRID}，{DT}，做到{END}秒"
    ),
}
def parse_flow_source(question):
    """从完整原题提取物理输入，不能用模型改写的题目代替。"""
    source=re.sub(r"\s+","",question.strip()).removesuffix("。")
    for family, pattern in CASE_PATTERNS.items():
        # fullmatch 要覆盖整道题；尾部另加的边界或源项不能被跳过。
        match=re.fullmatch(pattern,source)
        if match:
            break
    else:
        raise ValueError("原题没有完整匹配当前可独立核对的流动结构和输入写法。")
    f={key:float(value) for key,value in match.groupdict().items() if value is not None}
    if not all(math.isfinite(v) for v in f.values()):
        raise ValueError("原题含非有限参数。")
    lx,ly=(f["square"],)*2 if "square" in f else (f["lx"],f["ly"])
    dt,end,nu=f["dt"],f["end"],f["nu"]
    if not (.001<=min(lx,ly)<=max(lx,ly)<=100 and 0<nu<=10 and 1e-8<=dt<=1 and dt<=end<=20):
        raise ValueError("原题区域、黏性或时间超出本地后备求解范围。")
    c={"family":family,"size":[lx,ly],"dt":dt,"end":end,"viscosity":nu}
    steps=round(end/dt)
    if not 1<=steps<=1600 or not math.isclose(steps*dt,end,rel_tol=1e-12,abs_tol=0):
        raise ValueError("给定时间步不能在执行预算内恰好到达终止时间。")
    if family=="backward_step":
        sx,sy,h=f["sx"],f["sy"],f["h"]
        if not (.001<=h<=100 and 0<sx<lx and 0<sy<ly and
                f["ylo"]==f["alo"]==sy and f["yhi"]==f["ahi"]==ly and f["amp"]>=0):
            raise ValueError("台阶几何、左侧入口区间或入口函数不一致。")
        dims=[v/h for v in (lx,ly,sx,sy)]
        if not all(math.isclose(n,round(n),abs_tol=1e-9,rel_tol=0) for n in dims):
            raise ValueError("给定的网格步长不能与台阶及外边界对齐。")
        nx,ny=round(dims[0]),round(dims[1])
        c.update(step=[sx,sy],inlet=[sy,ly,f["amp"]],periodic=[False,False],initial="rest")
    else:
        nx,ny=int(f["nx"]),int(f["ny"])
    if not (4<=min(nx,ny) and nx*ny<=20000 and nx*ny*steps<=8_000_000):
        raise ValueError("网格或总步数超出本地后备执行预算。")
    c["grid"]=[nx,ny]
    if family=="forced_periodic":
        save=int(f["save"])
        if save>steps or steps//save>128:
            raise ValueError("输出间隔超出当前可保存的范围。")
        c.update(force=[f["fx"],f["fy"]],periodic=[True,True],initial="uniform",
                 velocity_initial=[f["u"],f["v"]],write_every=save)
    elif family=="forced_channel":
        if f["wall"]!=ly:
            raise ValueError("抛物线初值在顶壁不满足原题无滑移条件。")
        c.update(force=[f["fx"],f["fy"]],periodic=[True,False],initial="parabolic",
                 parabolic_scale=f.get("amp",1.))
    elif family=="boussinesq":
        if not (0<f["alpha"]<=10 and f["beta"]>=0):
            raise ValueError("热扩散率或设定为向上的浮力系数超出当前范围。")
        c.update(periodic=[False,False],initial="rest",
                 thermal={"diffusivity":f["alpha"],"left":f["tl"],"right":f["tu"],
                          "initial":f["ti"],"reference":f["tr"],"buoyancy":f["beta"]})
    elif family=="compressible":
        if not (1<f["gamma"]<=3 and f["gas"]>0 and f["k"]>0 and 0<f["split"]<lx
                and min(f["rl"],f["pl"],f["rr"],f["pr"])>0):
            raise ValueError("状态方程、分界点或初始压力密度未通过检查。")
        if not math.isclose(f["split"]*nx/lx,round(f["split"]*nx/lx),rel_tol=0,abs_tol=1e-9):
            raise ValueError("初始间断必须落在基准网格的单元面。")
        if any(f[v]!=0 for v in ("ul","vl","ur","vr")):
            raise ValueError("当前激波管后备执行要求初始速度满足端壁静止条件。")
        c.update(gamma=f["gamma"],gas_constant=f["gas"],conductivity=f["k"],split=f["split"],
                 left=[f[k] for k in ("rl","ul","vl","pl")],right=[f[k] for k in ("rr","ur","vr","pr")])
    return c
