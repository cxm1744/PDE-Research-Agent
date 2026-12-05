# PDE Research Agent 中文源码阅读指南

这份指南适合第一次读项目源码的人。先从一条请求读起：**用户交来方程和初边值条件，程序怎样找教程、决定能不能算、调用求解器，再把结果写成报告？**

## 1. 先选入口

| 想弄懂什么 | 从哪里打开 | 第一个要看的地方 |
|---|---|---|
| 新版统一入口、研究档案和预算 | [run_research_workflow.py](../scripts/run_research_workflow.py) | [research_workflow_cli.py](../src/research_workflow_cli.py) 的 `workflow()` 与 `prepare_plan()` |
| 原生教程自主续算、停止和交付 | [research_agent_cli.py](../src/research_agent_cli.py) | `native-study`、`review-delivery`；见 [V2 使用说明](research-agent-v2.md) |
| DeepSeek 读题、OpenFOAM 教程检索、找不到合适教程后的处理 | [research_tutorial_cli.py](../src/research_tutorial_cli.py) | `main()` → `draft_tutorial_plan()` |
| 直接给定方程或配置，调用 OpenFOAM、做网格对照 | [research_cli.py](../src/research_cli.py) | `main()` 的 `--question-file`、`--equations-file` 或 `--config` 分支 |
| 导入已完成的计算，或查累计报告的位置 | [research_history_cli.py](../src/research_history_cli.py) | `--add-run` 和 `--show` |

建议先看[独立运行指南](research-standalone.md)搭建环境，再从表里第一行的入口开始。先记住分工：**Agent 是整套流程；DeepSeek 提议计划；Python 代码检查计划并调用工具；数值场始终由 OpenFOAM 计算。** Matplotlib 根据这些数据画图。

## 2. 跟一条自然语言请求走一遍

![统一研究入口与原生教程续算：检索、核验、实算和独立交付](assets/research-agent-flow.svg)

新版建议先看[统一研究入口](research-workflow.md)：它将联网规划和断网实算分开，每次首轮都经过 DeepSeek；精确匹配的旧算例只作为设计参考。混合检索由 [research_hybrid_retrieval.py](../src/services/research_hybrid_retrieval.py) 负责。下面以教程 CLI 的兼容路径讲解底层组件；其中 `--auto-run` 命中后跳过模型，是该兼容入口的行为。

1. **读题：看 `draft_tutorial_plan()`。** 模型调用封装在 [research_router.py](../src/services/research_router.py) 的 `_call_json()`。系统消息提供任务说明和 JSON Schema，用户消息提供原题。当前研究流程实测用 `deepseek-flash`。Pydantic 检查输出结构；`grounding()` 只确认引句确实出现在原文里，所以有引句也不代表模型没有漏掉其他条件。
2. **检索：看 [research_tutorial_plan.py](../src/services/research_tutorial_plan.py) 的 `find_reference()`。** 它用模型给出的物理描述与求解器提示构造 Query，用 Qwen3-Embedding-0.6B 和 FAISS 检索 **248 条 OpenFOAM 教程结构记录**，再确认本地安装了对应教程。独立版的[检索模块](../src/services/research_retrieval.py)直接使用向量索引和对齐的 JSON 记录。检索到 `cavity` 只能说明它是候选，不能证明该算例能表达用户给出的边界和外力。
3. **分流：回到 `needs_algorithm_fallback()`。** 适配时，`--draft` 保存待审计划；对照原题确认后，用 `--confirmed-plan` 执行。[research_tutorial_execution.py](../src/services/research_tutorial_execution.py) 的 `execute_verified()` 把已审核配置交给 OpenFOAM。[独立运行器](../src/services/research_native_runner.py)直接启动 icoFoam 或 interFoam 并保存退出状态与日志。典型 `icoFoam` 路径复用教程的 `fvSchemes` 和 `fvSolution`，实际网格和初边值根据原题配置生成。
4. **没有合适适配：看 [research_openfoam_library.py](../src/services/research_openfoam_library.py)。** 已覆盖的热扩散用 `laplacianFoam`；周期常系数标量对流、异向扩散与反应用 OpenFOAM 接口编译 `pdeScalarFoam`。DeepSeek 写离散格式字典；扩展路径还写可以本地核对的 C++ 方程表达式。物理条件来自独立的原题解析模块：[热扩散](../src/services/research_heat_source.py)与[流动配置](../src/services/research_flow_source.py)，这两处不推进 PDE。通过验收的方案进入自定义算例库；用同一个 `--case-library` 提交完全匹配的条件可跳过模型和检索。未通过核对时只给 OpenFOAM 设计建议。
5. **验收：分开看「是否算完」和「误差有多大」。** 实算要核对终止时刻、输出字段和相应的数值诊断。只有匹配参考解时才报对应误差；同方法加密前后的差异要单独标明。原生后备路径的报表代码在 [research_openfoam_report.py](../src/services/research_openfoam_report.py)，常规流动报告在 [research_report.py](../src/services/research_report.py)。

**容易混淆的三种命令：** `--draft` 会检索并输出计划，但不求解；`--algorithm-design` 只问模型怎么设计，不检索也不求解；`--auto-run` 自动执行的是通过核对的**原生 OpenFOAM 后备或库中算例**。已有教程适配的执行仍通过审核入口。超出自动适配范围的设计建议不会被执行。

**台阶流和 Burgers 的执行链：** 在 [research_openfoam_flow_native.py](../src/services/research_openfoam_flow_native.py)
中，台阶流从原题建多块网格、按实际面心写入口速度并用 `icoFoam` 求解；双分量 Burgers
把核验过的方程片段编译为 `pdeBurgersFoam`，不施加压力或无散度约束。两条路径都检查终时刻、
做粗细网格与时间步的联合对照，通过配置与数值检查后才入库。对照差异不是相对真解误差。
原生工具失败时记录具体步骤和日志；对允许调整数值格式的求解失败，`--auto-run`
至多请求一次修正，首轮输出独立保留。若无法独立核对原题，则不启动求解。

另外，[research_openfoam_extra.py](../src/services/research_openfoam_extra.py) 包含双向恒定
体力、Boussinesq 温度浮力耦合、黏性导热激波管和圆盘 Allen–Cahn 的原生适配。
体力、浮力和非线性反应均以核对过的 C++ 片段进入求解器；激波管走原生
`rhoCentralFoam`，按给定气体参数重建温度、黏性与热导率。圆盘使用 Gmsh 生成
三角形截面的单层棱柱网格，由 OpenFOAM 求解。只有通过独立解析验收，或物理检查
与联合加密验收，才进入自定义算例库。

## 3. 算完后从哪些文件核对结果？

| 要看什么 | 从本轮输出目录里找什么 |
|---|---|
| 原题到底写了什么 | `original_question.txt` 或 `question_source.txt`，视入口而定 |
| 检索到了什么、为什么走后备 | `--auto-run` 生成的 `intake_plan.json`；OpenFOAM 教程执行的 `tutorial_execution.json` 还记录实际复用的配置 |
| 模型建议的方法最后如何成为配置 | `intake_plan.json` 中的 `openfoam_plan`，以及运行目录的 `case/system/fvSchemes`；扩展路径另有 `solver/pdeScalarFoam.C` |
| 实际算到了哪里、验收和误差是什么 | `results.json`；先看终止时刻和运行状态，再看参考或误差字段 |
| 想重新绘图 | 标量题的 `fields.npz`；OpenFOAM 原生场和配置在 `case/`，部分流动报告另有 `metrics.csv` |
| 想直接看报告 | 常见单轮输出为 `research_report.pdf`；原生闭合两相溃坝分支另有 `vof_report.json` |

## 4. 同一方程怎么连续跟进？

看 [research_history.py](../src/services/research_history.py) 的 `configure_study_archive()` 和 `append_run()`。两个求解入口共用这套逻辑。指定同一个 `--study-dir` 时，成功运行会保留在 `runs/`；`study.json` 登记每轮使用的条件、父运行、实际改动，并指向 `revisions/` 中的新报告版本。

例如，**先跑基准，再改扩散率，最后只加密网格**。第三轮用 `--follow-recommendation --study-parent R002` 关联第二轮。看到「父运行」时要分清：这是本轮依据哪份报告；本轮实际改了什么，要看配置差异。该参数负责记录关联，数值设置仍来自你提交的本轮题目。原生 `--follow-up` 属于另一条路线：它由 [research_followup.py](../src/services/research_followup.py) 使用已归档的网格和时间步对照，在预算内决定是否追加求解。

[research_history_report.py](../src/services/research_history_report.py) 的 `write_revision()` 生成中文对比索引和可比曲线，再附上历轮原有 PDF。改变区域、边界、初值或诊断量的结果仍可以在同方程档案里查到，但不会混到曲线叠图里。归档和报告合并不调用模型。

## 5. 动手：先跑一个不需要模型的例子

已有可用的 `foamagent:research` Docker 镜像时，在仓库根目录的 PowerShell 运行。镜像的构建前提见[项目运行文档](research.md)。如果计算目录已存在，换一个新的名字。

```powershell
$resultRoot = (New-Item -ItemType Directory -Force runs).FullName
docker run --rm --pull=never --network none --mount "type=bind,source=$resultRoot,target=/research" foamagent:research python src/research_cli.py --question-file examples/research/question_directional_diffusion.txt --output /research/reading-scalar-01
```

先打开[原题文件](../examples/research/question_directional_diffusion.txt)，再看 `runs/reading-scalar-01` 的 `question_audit.json`、`results.json` 和 `research_report.pdf`。对照三件事：**方程里的修正项有没有保留、终止时间是否相符、参考误差在哪里。** 这个例子用本地解析和 OpenFOAM 扩展求解；它不测试 RAG 或 DeepSeek 选法。需要已安装并加载 OpenFOAM v10 环境和 `wmake`，仅安装 Python 依赖无法求解。

如果想接着读评测代码，打开[新版 20 题题集](../benchmarks/research/openfoam_only_v3.json)和 [benchmark_openfoam_only.py](../scripts/benchmark_openfoam_only.py)。脚本区分三类结果：解析解误差、独立谱方法参考的误差，以及同方法加密差异。题集中用于评分的参考参数不作为模型读题的提示。
