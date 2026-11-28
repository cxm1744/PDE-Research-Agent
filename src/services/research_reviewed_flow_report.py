"""Chinese report with terminal fields and kinetic energy for reviewed runs."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np


LABELS={"velocity":"速度","pressure":"压力","temperature":"温度","density":"密度"}
INK="#16334a"
TEAL="#087e80"
PHYSICS={
    "G07":"体力补偿黏性作用，解析稳态速度呈抛物线；由初态出发检验离散解是否维持这一平衡。",
    "G10":"周期域没有壁阻；整体动量随恒定体力增加。实算保留了全部空间项。",
    "C07":"入口持续供流，台阶改变下游速度分布。出口速度外推与压力校正共同确定面通量。",
    "C09":"热壁与冷壁产生温差；温度改变浮力，速度反过来输运温度。",
    "C10":"初始压差产生压缩与膨胀波；黏性和热通量参与输运，绝热静止壁不交换能量。",
}
NEXT={
    "G07":"加密近壁网格，单独检验无滑移边界离散对误差的影响。",
    "G10":"可用非均匀初值进一步检验施力、压力投影和对流相互作用。",
    "C07":"继续加密台阶角点并单独缩小时间步；与匹配入口曲线及出口条件的独立结果对照。",
    "C09":"补独立对照或另一套离散，比较瞬态速度和壁面热流。",
    "C10":"采用匹配黏性、导热及边界的高分辨率参考，并检验激波厚度与波前位置。",
}


def _font():
    for f in (
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"),
    ):
        if f.is_file():
            font_manager.fontManager.addfont(f)
            return font_manager.FontProperties(fname=f).get_name()
    raise RuntimeError("需要可用的微软雅黑或 Droid Sans Fallback 中文字体。")


def comparison_line(row):
    detail=row["comparison"]
    if detail["kind"]=="none":
        return "未匹配到解析解或独立数值参考，本次不报告相对误差。"
    if detail["kind"]=="analytic_absolute_only":
        return f"解析参考为零，报告绝对 L² 误差  {detail['absolute_l2']:.3g}。"
    values="；".join(f"{LABELS[k]} {v:.4%}" if v>=1e-7 else f"{LABELS[k]} < 0.00001%"
                    for k,v in detail["relative_l2"].items() if k!="pressure")
    if detail["kind"]=="analytic":
        return f"解析解对照：终时刻相对误差  {values}。"
    return f"同方法加密对照：终时刻相对差异  {values}。"


def report(out, cases, filename="reviewed-flow-report-zh.pdf"):
    """One A4 page per case; export source plots as PNGs."""
    with matplotlib.rc_context({"font.family":["DejaVu Sans",_font()],"font.size":10,"pdf.fonttype":42,
                               "pdf.compression":0,
                               "axes.spines.top":False,"axes.spines.right":False}):
        with PdfPages(out/filename,metadata={"Title":"Foam-Agent 流动实算报告"}) as pdf:
            for index,(name, row, result) in enumerate(cases,1):
                case_dir=out/name
                case_dir.mkdir(exist_ok=True)
                fig=plt.figure(figsize=(8.27,11.69))
                fig.text(.09,.946,f"FOAM-AGENT  /  原题实算复验   {index}/{len(cases)}",color=TEAL)
                title=row["title"] if name=="simulation" else f"{name}  {row['title']}"
                fig.text(.09,.9,title,fontsize=23,color=INK)
                nx,ny=row["grid"]
                fig.text(.09,.861,f"网格 {nx} × {ny}；时间步 {row['dt']:g}；已到终时刻 {row['time']:g}。",
                         color=INK)
                fig.text(.09,.833,comparison_line(row),color=INK,fontsize=10)
                kind=row["comparison"]["kind"]
                figure_text={
                    "analytic":"解析解已匹配原题。",
                    "analytic_absolute_only":"解析解已匹配原题。",
                    "same_method_refinement":"加密使用相同数值方法；不是与真解的误差。",
                    "none":"已核对终止时间与数值诊断，精度尚待独立验证。",
                }[kind]
                fig.text(.09,.807,figure_text,color=INK,fontsize=9)
                sub=fig.add_gridspec(2,2,left=.11,right=.9,bottom=.24,top=.765,wspace=.42,hspace=.49)
                ax=fig.add_subplot(sub[0,0])
                extra=fig.add_subplot(sub[0,1])
                e=fig.add_subplot(sub[1,:])
                x,y,mask=result["x"],result["y"],result["mask"]
                field=result["fields"]
                hx,hy=x[1]-x[0],y[1]-y[0]
                extent=(0,x[-1]+hx/2,0,y[-1]+hy/2)
                def field_plot(axis, arr, title, cmap):
                    actual=arr[mask]
                    if np.ptp(actual)<=1e-12*max(1.,np.max(np.abs(actual))):
                        mid=float(actual.mean())
                        margin=max(.05*abs(mid),1e-10)
                        limits={"vmin":mid-margin,"vmax":mid+margin}
                        title+="（近似均匀）"
                    else:
                        limits={}
                    img=axis.imshow(np.ma.masked_where(~mask,arr),extent=extent,origin="lower",
                                    aspect="auto",interpolation="nearest",cmap=cmap,**limits)
                    fig.colorbar(img,ax=axis,pad=.04,shrink=.8)
                    axis.set(title=title,xlabel="x",ylabel="y")
                field_plot(ax,np.linalg.norm(field["velocity"],axis=0),"终时刻速度大小","viridis")
                if "density" in field:
                    field_plot(extra,field["density"],"终时刻密度","plasma")
                elif "temperature" in field:
                    field_plot(extra,field["temperature"],"终时刻温度","coolwarm")
                else:
                    field_plot(extra,field["pressure"],"终时刻压力","coolwarm")
                hist=result["history"]
                e.plot([r["t"] for r in hist],[r["energy"] for r in hist],color=TEAL,lw=2)
                e.set(title="总动能随时间的变化",xlabel="时间",ylabel="动能")
                e.grid(alpha=.25)
                fig.text(.09,.174,row.get("physics") or PHYSICS[name],color=INK,fontsize=9.5)
                fig.text(.09,.137,"下一步："+(row.get("next") or NEXT[name]),color=INK,fontsize=9.5)
                fig.text(.09,.088,"参考：LeVeque，有限体积法（2002）；Chorin，投影法（1968）。",color=INK,fontsize=9)
                pdf.savefig(fig)
                fig.savefig(case_dir/"figures-zh.png",dpi=140)
                plt.close(fig)
