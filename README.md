# PDE Research Agent

可独立运行的 OpenFOAM 偏微分方程数值实验 Agent，最初基于 [Foam-Agent](https://github.com/csml-rpi/Foam-Agent) 扩展。输入方程和初边值后，系统查找可复用算例或检索教程；没有适配教程时，可为受支持的题型生成 OpenFOAM 原生配置或经核验的 C++ 方程片段。实算交给 OpenFOAM v10。

![独立版技术流程：原题、四条执行路径、OpenFOAM 实算、验收与归档](docs/assets/research-agent-flow.svg)

- **原题校验**：保留方程项、系数、区域和初边值。找到了候选教程，但无法按原题运行时，不会自动换题。
- **实验归档**：针对同一方程记录父运行、参数差异和所沿用的建议。累计报告附入历轮原报告。
- **可复现结果**：保留原题、执行配置、数值场和验收记录；图表由 Matplotlib 根据实际求解数据绘制。

## 独立运行（推荐）

研究入口可只基于 Foundation OpenFOAM v10 运行，不必安装 Foam-Agent。独立镜像、离线示例和 DeepSeek＋RAG 配置见 [独立运行指南](docs/research-standalone.md)。此前版本的镜像命令保留在下面。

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

此前发布版的 [20 题评测](benchmarks/research/openfoam_only_v4.json)含 10 道有解析解题和 10 道无解析解题。首轮 20 道均完成 OpenFOAM 实算；解析解组均通过 3% 阈值，最大终时刻相对 L² 误差为 1.6322%。无解析解组中，2 道通过独立谱参考验收，8 道报告同方法加密差异。12 道自定义算例通过验证后入库。

另有 5 个原生教程的五轮续算评测，使用本地规则根据候选试跑选取网格或时间上的调整。这个评测不调用大模型，也不代表 DeepSeek 自主规划水平。

- [中文源码阅读指南](docs/research-code-guide-zh.md)
- [完整运行说明](docs/research.md)
- [单后端评测脚本](scripts/benchmark_openfoam_only.py)
- [多策略续算评测脚本](scripts/benchmark_adaptive_tutorials.py)
- [GitHub 上传说明](GITHUB_UPLOAD.md)
- [来源与许可证](THIRD_PARTY_NOTICES.md)
