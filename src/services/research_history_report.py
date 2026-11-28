"""Chinese comparison pages followed by full original reports."""

import json
from pathlib import Path
import unicodedata

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from pypdf import PdfWriter

from .research_history import EQUATIONS, history_curve


INK="#16334a"
TEAL="#087e80"
NAMES=dict(domain="区域边长",grid="网格",dt="步长",end="终止时间",boundary="边界",
           coefficients="系数",diffusivity="扩散率",diffusivity_x="x 扩散率",diffusivity_y="y 扩散率",
           viscosity="黏性",force="体力",buoyancy="浮力系数",reference="参考温度",initial="初值",
           write_every="写出间隔",field="未知量",temperature="温度")
KINDS={"baseline":"基准","update":"调整条件","followup":"跟进建议"}


def _font():
    for path in (Path("C:/Windows/Fonts/msyh.ttc"),
                 Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf")):
        if path.is_file():
            font_manager.fontManager.addfont(path)
            return font_manager.FontProperties(fname=path).get_name()
    for font in font_manager.fontManager.ttflist:
        if font.name in {"Noto Sans CJK SC","Source Han Sans SC","PingFang SC","SimHei"}:
            return font.name
    raise RuntimeError("累计报告需要可用的中文字体。")


def _wrap(value,width=88):
    text=""
    units=0
    for char in value:
        n=2 if unicodedata.east_asian_width(char) in ("F","W","A") else 1
        if text and units+n>width:
            yield text
            text=""
            units=0
        text+=char
        units+=n
    if text:
        yield text


def _pretty(value):
    if value is None:
        return "—"
    return json.dumps(value,ensure_ascii=False,separators=(", ",": ")) if not isinstance(value,str) else value


def _change(change):
    if change["setting"]=="subruns":
        grids=[]
        for sub in change["after"] or []:
            if sub.get("grid"):
                grid="×".join(map(str,sub["grid"]))
                grids.append(f"{grid} 格" + (f"，步长 {sub['delta_t']:g}" if "delta_t" in sub else ""))
            else:
                grids.append(sub.get("name","已记录求解"))
        return "本轮追加计算："+"；".join(grids) if grids else "本轮没有追加求解。"
    label=" / ".join(NAMES.get(k,k) for k in change["setting"].split("."))
    return f"{label}：{_pretty(change['before'])} → {_pretty(change['after'])}"


def _accuracy(run):
    d=run["metrics"]
    values=d.get("relative_l2")
    if isinstance(values,dict) and values and d.get("kind")=="analytic":
        return "解析对照相对误差 "+ "、".join(f"{v:.4%}" if v>=1e-8 else "< 0.000001%"
                                              for v in values.values())
    if d.get("kind")=="study":
        return "对照结果见本轮原报告"
    if d.get("kind")=="analytic_absolute_only":
        return f"解析对照绝对误差 {d['absolute_l2']:.3g}"
    return "未在索引中报告解析误差；见本轮原报告"


def _compatible_curves(root,runs):
    last=runs[-1]
    last_curve=history_curve(root/last["path"],last)
    if not last_curve:
        return []
    curves=[]
    for run in runs:
        if any(run["settings"].get(k)!=last["settings"].get(k)
               for k in ("domain","boundary","initial","field")):
            continue
        curve=history_curve(root/run["path"],run)
        if curve and curve[0]==last_curve[0]:
            curves.append((run["id"],curve))
    return curves


def write_revision(root,dest,manifest):
    runs=manifest["runs"]
    title=EQUATIONS[manifest["equation_key"]]
    # A Markdown index keeps all fields and links; the PDF has a compact overview.
    md=[f"# {title}｜累计研究报告","",f"已保存 **{len(runs)}** 轮。各轮原始报告和数据独立归档。","",
        "| 轮次 | 总结 | 父运行 | 网格 | 时间步 | 终止时间 | 验收摘要 |",
        "|---|---|---|---|---:|---:|---|"]
    for run in runs:
        c=run["settings"]
        grid="×".join(map(str,c["grid"]))
        md.append(f"| {run['id']} | {KINDS[run['kind']]}／{run['solver']} | {run['parent'] or '—'} | "
                  f"{grid} | {c['dt']:g} | {run['time']:g} | {_accuracy(run)} |")
    md+=["","误差按各自报告的参考定义使用，不能把不同问题的误差直接当作参数效应。",""]
    for run in runs:
        here=(Path("../..")/run["path"]).as_posix()
        md.extend([f"## {run['id']} {KINDS[run['kind']]}","",
                   f"父运行：{run['parent'] or '无'}。"])
        if run["followed_recommendation"]:
            md.append(f"沿用 {run['parent']} 的建议：{run['followed_recommendation']}")
        if run["note"]:
            md.append(f"本轮目的：{run['note']}")
        for ch in run["changes"]:
            md.append("- "+_change(ch))
        if run["parent"] and not run["changes"]:
            md.append("与父运行的已记录设置一致。")
        if run["next"]:
            md.append(f"本轮下一步建议：{run['next']}")
        link=lambda label,file:f"[{label}](<{here}/{file}>)"
        refs=[link("运行结果",run["result_file"])]
        if run["source_file"]:
            refs.insert(0,link("原题",run["source_file"]))
        if run["original_pdf"]:
            refs.append(link("原始报告",run["original_pdf"]))
        md.extend([""," · ".join(refs),""])
    (dest/"study-report-zh.md").write_text("\n".join(md)+"\n",encoding="utf-8")
    summary=dest/"comparison-pages-zh.pdf"
    with matplotlib.rc_context({"font.family":["DejaVu Sans",_font()],"pdf.fonttype":42,"pdf.compression":0}):
        with PdfPages(summary) as pdf:
            def page(label):
                fig=plt.figure(figsize=(8.27,11.69))
                fig.text(.09,.945,f"FOAM-AGENT / 研究档案    {label}",fontsize=10,color=TEAL)
                fig.text(.09,.897,title,fontsize=20,color=INK)
                fig.text(.09,.855,f"共 {len(runs)} 轮。后附各轮原报告，保留原有图表、正文和参考依据。",fontsize=10,color=INK)
                return fig
            for i in range(0,len(runs),4):
                fig=page("对比索引")
                y=.804
                for run in runs[i:i+4]:
                    c=run["settings"]
                    grid="×".join(map(str,c["grid"]))
                    fig.text(.09,y,f"{run['id']}  {KINDS[run['kind']]}     父运行 {run['parent'] or '—'}",
                             fontsize=13,color=TEAL)
                    y-=.027
                    body=[f"网格 {grid}；步长 {c['dt']:g}；终止时间 {run['time']:g}。{_accuracy(run)}。"]
                    if not run["parent"]:
                        body.append("已记录系数："+"；".join(
                            f"{NAMES.get(k,k)} {_pretty(v)}" for k,v in c["coefficients"].items()))
                    elif run["changes"]:
                        body.append("相对父运行："+"；".join(_change(ch) for ch in run["changes"]))
                    else:
                        body.append("与父运行的已记录设置一致。")
                    if run["followed_recommendation"]:
                        body.append("父报告建议："+run["followed_recommendation"])
                    if run["note"]:
                        body.append("本轮目的："+run["note"])
                    if not run["original_pdf"]:
                        body.append("本轮原结果为结构化文件，可在档案中查看。")
                    lines=[line for value in body for line in _wrap(value)]
                    for line in lines[:5]:
                        fig.text(.09,y,line,fontsize=9.5,color=INK,parse_math=False)
                        y-=.021
                    if len(lines)>5:
                        fig.text(.09,y,"详细改动见同目录 Markdown 索引。",fontsize=9,color=INK)
                        y-=.02
                    y-=.031
                pdf.savefig(fig)
                plt.close(fig)
            curves=_compatible_curves(root,runs)
            if len(curves)>1:
                fig=page("同口径曲线")
                ax=fig.add_axes((.13,.28,.77,.49))
                for ident,(kind,t,v) in curves[-12:]:
                    ax.plot(t,v,label=ident,lw=1.8)
                ax.set(xlabel="实际时间",ylabel=kind)
                ax.grid(alpha=.2)
                ax.legend(frameon=False,ncols=3)
                fig.text(.09,.2,"仅并排显示区域、初值、边界和诊断量与当前一轮相同的数据。",
                         fontsize=10,color=INK)
                fig.text(.09,.168,"曲线保留各自实际保存时刻；参数变化与离散变化见对比索引。",
                         fontsize=10,color=INK)
                if len(curves)>12:
                    fig.text(.09,.136,"本页显示最近 12 条；全部原图仍在附录。",fontsize=10,color=INK)
                pdf.savefig(fig)
                plt.close(fig)
    writer=PdfWriter()
    try:
        writer.append(summary,outline_item="研究档案：对比索引",import_outline=False)
        for run in runs:
            if run["original_pdf"]:
                writer.append(root/run["path"]/run["original_pdf"],outline_item=f"{run['id']} 原始报告",
                              import_outline=False)
        writer.add_metadata({"/Title":f"{title} 累计研究报告","/Subject":f"共 {len(runs)} 轮"})
        with (dest/"study-report-zh.pdf").open("wb") as file:
            writer.write(file)
    finally:
        writer.close()
