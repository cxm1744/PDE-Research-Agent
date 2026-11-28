"""Render the provenance and numerical evidence in Chinese."""

import textwrap
from pathlib import Path

from matplotlib import font_manager, rc_context

from .research_report import INK, ORANGE, TEAL, PdfPages, plt


BOUNDARIES = {
    "periodic": "周期边界",
    "dirichlet_zero": "边界值固定为零",
    "neumann_zero": "边界法向导数为零",
}
HANDLERS = {
    "wrap": "周期回绕",
    "odd_reflection": "奇反射",
    "even_reflection": "偶反射",
}
INTEGRATORS = {"explicit_euler": "显式欧拉法", "rk4": "四阶龙格–库塔法"}


def _chinese_font():
    for path in (
        Path("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"),
        Path("C:/Windows/Fonts/msyh.ttc"),
    ):
        if path.is_file():
            font_manager.fontManager.addfont(path)
            return font_manager.FontProperties(fname=path).get_name()
    for family in ("Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC", "SimHei"):
        if any(font.name == family for font in font_manager.fontManager.ttflist):
            return family
    raise RuntimeError("生成中文报告需要安装中文字体，例如 Noto Sans CJK SC。")


def generate_report(out, result, trial):
    problem = result["problem"]
    recipe = result["algorithm"]
    terminal = result["terminal"]
    numerical = terminal["relative_l2_error"]
    symbol = r"\mathrm{" + problem["field"].replace("_", r"\_") + "}"
    equation = rf"$\partial_t {symbol} = \kappa (\partial_{{xx}}{symbol} + \partial_{{yy}}{symbol})$"
    reference = result["provenance"].get("tutorial_candidate") or {}
    label = (
        f"{reference['case']}（{reference['solver']}）"
        if reference.get("status") == "selected" else "无"
    )
    sections = [
        ("原题与实际设置", [
            f"二维无源扩散，变量 {problem['field']}，扩散系数 {problem['diffusivity']:g}。",
            f"区域：[0, {problem['lx']:g}] × [0, {problem['ly']:g}]。",
            f"边界：x 方向{BOUNDARIES[result['boundaries'][0]]}；"
            f"y 方向{BOUNDARIES[result['boundaries'][1]]}。",
            f"初值：{problem['field']} = {problem['initial']}。",
            f"网格 {problem['nx']} × {problem['ny']}，步长 {problem['dt']:g}，已算至 t = {terminal['time']:g}。",
        ]),
        ("Agent 选用的数值方法", [
            f"在单元中心用中心差分离散二阶导数；以{INTEGRATORS[recipe['evolution']]}推进时间。",
            "边界处理：" + "；".join(
                f"{row['axis']} 方向{HANDLERS[row['boundary_handler']]}" for row in recipe["axes"]
            ) + "。",
            f"本地程序复核：稳定性指标 {result['stable_bound']:.5g} ≤ 1，"
            f"保守的时间步上限为 {result['verified_conservative_dt_limit']:.7g}。",
            f"检索候选：{label}。计算未使用 OpenFOAM 教程文件。",
        ]),
        ("解析解对照与物理解释", ([
            f"初值是满足原题边界的拉普拉斯特征模态，特征值为 {result['independent_continuous_eigenvalue']:.7g}。",
            rf"${symbol}(t,x,y) = {symbol}(0,x,y)\exp(-\kappa\lambda t)$",
            f"在同一组网格中心比较两组值：终时刻相对 L² 误差为 {numerical:.5%}。",
            "无源扩散使该模态按指数衰减；下页给出场分布和范数随时间的变化。",
        ] if numerical is not None else [
            "没有确认可用的解析解，因此不报告相对误差。",
            "无源扩散会耗散标量场的平方积分；仅凭范数曲线无法验证结果精度。",
        ])),
        ("下一步与参考文献", [
            "分别加密空间网格和减小时间步，检查哪项对终时刻误差影响更大。",
            "LeVeque（2007），《常微分方程与偏微分方程的有限差分方法》。",
            "https://doi.org/10.1137/1.9780898717839",
        ]),
    ]
    md = ["# 二维标量扩散研究报告", "", equation, ""]
    for title, items in sections:
        md.extend([f"## {title}", "", *[f"- {item}" for item in items], ""])
    md.extend(["![终时刻场与范数曲线](final-field.png)", ""])
    (out / "research_report.md").write_text("\n".join(md), encoding="utf-8")

    with rc_context({
        "font.family": ["DejaVu Sans", _chinese_font()], "pdf.fonttype": 42,
    }), PdfPages(out / "research_report.pdf", metadata={"Title": "二维标量扩散研究报告"}) as pdf:
        cover = plt.figure(figsize=(8.27, 11.69))
        cover.text(.09, .944, "FOAM-AGENT / 自动生成求解方案", fontsize=11, color=TEAL)
        cover.text(.09, .899, "二维标量扩散研究报告", fontsize=24, color=INK)
        cover.text(.09, .863, equation, fontsize=14, color=TEAL)
        y = .815
        for title, items in sections:
            cover.text(.09, y, title, fontsize=13, color=TEAL)
            y -= .031
            for item in items:
                lines = textwrap.wrap(item, width=55, break_long_words=False) if "$" not in item else [item]
                for line in lines:
                    cover.text(.09, y, line, fontsize=10.5, color=INK)
                    y -= .022
            y -= .022
        pdf.savefig(cover)
        plt.close(cover)

        fig, (ax, history) = plt.subplots(2, 1, figsize=(8.27, 8), layout="constrained")
        field = ax.imshow(
            trial["field"][-1], extent=(0, problem["lx"], 0, problem["ly"]), origin="lower",
            interpolation="nearest", cmap="coolwarm",
        )
        fig.colorbar(field, ax=ax, label=f"标量 {problem['field']}", shrink=.85)
        ax.set(title=f"终时刻场分布（t = {terminal['time']:g}）", xlabel="x", ylabel="y")
        hist = trial["history"]
        history.plot(trial["time"], [row["l2_norm"] for row in hist],
                     "o-", ms=3, color=TEAL, label="数值解")
        if numerical is not None:
            history.plot(trial["time"], [row["analytic_l2_norm"] for row in hist],
                         "--", color=ORANGE, label="解析解")
        history.set(title="标量场范数随时间的变化", xlabel="时间", ylabel="L² 范数")
        history.grid(alpha=.2)
        history.legend(frameon=False)
        fig.savefig(out / "final-field.png", dpi=165)
        pdf.savefig(fig)
        plt.close(fig)
