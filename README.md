# PDE Research Agent

可独立运行的 OpenFOAM 偏微分方程数值实验 Agent，最初基于 [Foam-Agent](https://github.com/csml-rpi/Foam-Agent) 扩展。提交原题后，统一入口使用 DeepSeek 规划、混合检索寻找参考，由 Python 核验并调度 OpenFOAM v10 实算。研究过程可归档，并可在受支持的入口继续设计对照实验、从已验收的轮次中选择主交付。

![统一研究入口和原生教程续算：DeepSeek 规划、混合检索、Python 核验、OpenFOAM 实算与独立交付](docs/assets/research-agent-flow.svg)

- **原题校验**：保留方程项、系数、区域和初边值。找到了候选教程，但无法按原题运行时，不会自动换题。
- **实验归档与交付**：同一研究保留父运行、参数差异和历轮报告。原生教程研究用实测对照决定是否追加实验；停下后再独立选择主交付轮次。
- **可复现结果**：保留原题、执行配置、数值场和验收记录；图表由 Matplotlib 根据实际求解数据绘制。

## 独立运行（推荐）

研究入口可只基于 Foundation OpenFOAM v10 运行，不必安装 Foam-Agent。独立镜像、离线示例和 DeepSeek＋RAG 配置见 [独立运行指南](docs/research-standalone.md)。此前版本的镜像命令保留在下面。

[单入口研究流程](docs/research-workflow.md)可直接提交原题、研究目录和预算，自动分开联网规划、断网实算与累计归档。

可选的 [V2 实验工作流](docs/research-agent-v2.md)支持有预算的迭代决策、混合检索和经验证的算例生成。

## 兼容版启动（Windows PowerShell）

在本目录运行，先启动 Docker Desktop 并使用 Linux 容器。构建会下载运行依赖与 Qwen3-Embedding-0.6B 权重；源码 ZIP 无需 Git LFS。Docker 会自动还原并验查随包提供的 Foundation OpenFOAM v10 语料。

```powershell
docker build --platform linux/amd64 -f docker/Dockerfile -t foamagent:local .
docker build --platform linux/amd64 -f docker/Dockerfile.research -t foamagent:research .
```

先跑这道无需 API Key 的本地标量题。每次使用新的输出名：

```powershell
$resultRoot = (New-Item -ItemType Directory -Force research-runs).FullName
docker run --rm --network none --mount "type=bind,source=$resultRoot,target=/research" foamagent:research python src/research_cli.py --question-file examples/research/question_directional_diffusion.txt --output /research/scalar-first
```

需要测试 DeepSeek 读题及自动后备求解时，把 `.env.example` 复制为 `.env`，用文本编辑器填写自己的 `DEEPSEEK_API_KEY`，再运行：

```powershell
docker run --rm --env-file .env --mount "type=bind,source=$resultRoot,target=/research" foamagent:research python src/research_tutorial_cli.py --question examples/research/question_mixed_heat.txt --auto-run --study-dir /research/heat-study
```

`--auto-run` 只自动执行已核对的后备方案。直接复用原生教程的路径使用 `--draft` 和 `--confirmed-plan`。样例运行完后，先查看单轮的 `research_report.pdf`、`results.json`，或同一研究档案的累计报告。沿用同一个 `--study-dir` 可追加新一轮。

## 适用范围与验证

本发布包默认只提供 **Foundation OpenFOAM v10 + Qwen3-Embedding-0.6B** 对应的语料和索引（教程结构索引含 248 条记录）。未附其他目标、其他嵌入模型索引或可选的大型网格示例。超出本地求解器和原题核对能力的题型，可以返回设计建议，但不一定能直接实算。

| 评测 | 交付与数值验收 | 调用与用时 |
| --- | --- | --- |
| [20 题冷启动复测](benchmarks/research/openfoam_only_v4.json) | 自定义算例库以空库开始，20/20 完成 OpenFOAM 实算，12 道生成方案后验收入库。解析组 10/10 通过 3% 阈值，最大终时刻相对 L² 误差 1.6322%；其余 2 道通过独立谱参考验收，8 道报告同方法加密场差。 | 32 次模型调用，51,604 token；批次墙钟 295.59 秒。 |
| 五个原生教程自主续算复测 | 每题最多五轮，完成 19 轮实算；4/5 正常结束诊断，5/5 交付主结果。 | 25 次模型调用，50,027 token；三任务并发墙钟 64.94 秒，不含事后评分。 |

20 题由评测入口覆盖多条已支持的 OpenFOAM 路径，不能视为统一入口覆盖了全部题型。旧版 25 轮本地规则续算是独立基线。执行完成、主结果交付、通过精度阈值是不同的指标；加密场差不等于真解误差。

- [中文源码阅读指南](docs/research-code-guide-zh.md)
- [完整运行说明](docs/research.md)
- [单后端评测脚本](scripts/benchmark_openfoam_only.py)
- [多策略续算评测脚本](scripts/benchmark_adaptive_tutorials.py)
- [GitHub 上传说明](GITHUB_UPLOAD.md)
- [来源与许可证](THIRD_PARTY_NOTICES.md)
