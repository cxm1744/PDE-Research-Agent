"""Chinese report for the native scalar workflow."""

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from .research_generated_report import _chinese_font


def report(output, result, fields, x, y, times):
    nx,ny=result["shape"]
    lx,ly=result["domain"]
    e=result["terminal"]["relative_l2_error"]
    note=f"解析参考相对 L² 误差 {e:.5%}。" if e is not None else "解析参考范数近零，不报告相对误差。"
    next_step="固定时间步加密网格，再固定网格缩小时间步，比较各自对误差的影响。"
    result["next"]=next_step
    lines=[
        f"求解器：OpenFOAM v10 / {result['backend']}。",
        f"区域 [0, {lx:g}] × [0, {ly:g}]；网格 {nx} × {ny}；终止时间 {times[-1]:g}。",
        note,
        "复用已验证的自定义算例。" if result["case_library_hit"] else
        "首次验算：通过入库阈值。" if result["registered"] else "本轮未新增算例库记录。",
    ]
    (output/"research_report.md").write_text("# OpenFOAM 标量实验\n\n"+"\n".join("- "+line for line in lines)+
                                             "\n\n## 下一步\n\n"+next_step+"\n",encoding="utf-8")
    with plt.rc_context({"font.family":["DejaVu Sans",_chinese_font()],"pdf.fonttype":42,
                         "pdf.compression":0}), PdfPages(output/"research_report.pdf") as pdf:
        fig=plt.figure(figsize=(8.27,11.69))
        fig.text(.10,.92,"OpenFOAM 标量实验报告",fontsize=22,color="#16334a")
        for i,line in enumerate(lines):
            fig.text(.10,.86-i*.028,line,fontsize=10,color="#16334a")
        ax=fig.add_axes((.13,.44,.75,.24))
        img=ax.imshow(fields[-1],extent=(0,lx,0,ly),origin="lower",aspect="auto",cmap="coolwarm")
        fig.colorbar(img,ax=ax,label=result["field"])
        ax.set(xlabel="x",ylabel="y",title="终时刻场")
        norm=fig.add_axes((.13,.17,.75,.17))
        norm.plot(times,np.sqrt(lx*ly/(nx*ny)*np.sum(fields**2,axis=(1,2))),color="#087e80")
        norm.set(xlabel="时间",ylabel="L² 范数",title="标量范数随时间变化")
        norm.grid(alpha=.2)
        fig.text(.10,.07,"下一步："+next_step,fontsize=9,color="#16334a")
        pdf.savefig(fig)
        fig.savefig(output/"final-field.png",dpi=120)
        plt.close(fig)


def flow_report(output,result,data):
    """Reports a completed native run and separately labels refinement evidence."""
    v=result["validation"]
    if v is None:
        comparison="本轮复用已通过验证的算例。"
    elif v["kind"]=="analytic":
        comparison=f"终时刻相对解析误差 {v['relative_l2_error']:.7%}。"
    elif v["kind"]=="reference_unavailable":
        comparison="基准求解已完成；参考验算未通过，未入库。"
    else:
        comparison=f"粗细网格与时间步的终时刻相对差异 {v['relative_l2_difference']:.4%}；不是相对真解误差。"
    shape=" × ".join(str(n) for n in result["shape"])
    scalar=result.get("scalar_field")
    field_title=f"标量 {scalar}" if scalar else "速度大小"
    grid_text=f"{shape} 个单层三角棱柱单元" if scalar else shape
    notes=[f"OpenFOAM 求解器：{result['backend']}；已到原题终时刻 {result['terminal']['time']:g}。",
           f"基准网格：{grid_text}。", comparison]
    if "relative_inlet_outlet_flux_imbalance" in result["diagnostics"]:
        notes.append(f"进出口相对通量不平衡：{result['diagnostics']['relative_inlet_outlet_flux_imbalance']:.3e}。")
    if result["registered"]:
        notes.append("已通过验收并加入自定义算例库。")
    elif v and v["kind"]!="reference_unavailable" and not v["passed"]:
        notes.append(f"未达到入库阈值 {v['threshold']:.0%}，本轮不入库。")
    next_step="分别改变网格和时间步，固定另一个条件，检查差异由哪一项主导。"
    result["next"]=next_step
    (output/"research_report.md").write_text("# OpenFOAM 流动实验\n\n"+"\n".join("- "+line for line in notes)
                                             +"\n\n## 下一步\n\n"+next_step+"\n",encoding="utf-8")
    with plt.rc_context({"font.family":["DejaVu Sans",_chinese_font()],"pdf.fonttype":42}), \
            PdfPages(output/"research_report.pdf") as pdf:
        fig=plt.figure(figsize=(8.27,11.69))
        fig.text(.1,.92,"OpenFOAM 流动实验报告",fontsize=21,color="#16334a")
        for i,line in enumerate(notes):
            fig.text(.1,.86-i*.025,line,fontsize=9.8,color="#16334a")
        ax=fig.add_axes((.13,.43,.75,.23))
        visible=data["field"][-1,:,0] if scalar else np.linalg.norm(data["field"][-1],axis=-1)
        plot=ax.scatter(data["x"],data["y"],c=visible,marker="s",s=7,cmap="viridis",linewidths=0)
        fig.colorbar(plot,ax=ax)
        ax.set(xlabel="x",ylabel="y",title="终时刻"+field_title)
        if scalar:
            ax.set_aspect("equal",adjustable="box")
        norm=fig.add_axes((.13,.17,.75,.17))
        l2=np.sqrt(np.sum(np.sum(data["field"]**2,axis=-1)*data["volume"][None,:],axis=1))
        norm.plot(data["times"],l2,color="#087e80")
        norm.set(xlabel="时间",ylabel="L² 范数",title=field_title+"的范数随时间变化")
        norm.grid(alpha=.2)
        fig.text(.1,.07,"下一步："+next_step,fontsize=9,color="#16334a")
        pdf.savefig(fig)
        fig.savefig(output/"final-field.png",dpi=120)
        plt.close(fig)
