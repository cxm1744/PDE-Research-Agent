# 单独运行 PDE Research Agent

独立入口使用 **Foundation OpenFOAM v10** 求解，不安装 Foam-Agent，不调用它的 LangGraph、MCP、通用检索或算例执行模块。Python 负责读题、检索、核对、运行和出报告。原项目的来源与许可见 [第三方声明](../THIRD_PARTY_NOTICES.md)。

## Windows：用 Docker Desktop

在仓库根目录打开 PowerShell，先启动 Docker Desktop（Linux 容器）。构建独立镜像：

```powershell
docker build --platform linux/amd64 -f docker/Dockerfile.standalone -t pde-research-agent .
$runs = (New-Item -ItemType Directory -Force research-runs).FullName
```

只需直接输入、OpenFOAM 本地计算和归档，不用教程检索时，可将构建命令中的 -t pde-research-agent 改为 --target core -t pde-research-agent。两个目标都以原生 OpenFOAM 镜像为底座。完整镜像会安装 Qwen/FAISS 所需的库，Qwen 模型权重在首次检索时获取，可由 Docker 卷保留。

先试一个不联网、不调用 DeepSeek 的题：

```powershell
docker run --rm --network none --mount "type=bind,source=$runs,target=/research" pde-research-agent python src/research_cli.py --question-file examples/research/question_directional_diffusion.txt --output /research/standalone-scalar
```

使用已知配置跑不可压流，并保留研究历史：

```powershell
docker run --rm --network none --mount "type=bind,source=$runs,target=/research" pde-research-agent python src/research_cli.py --config examples/research/taylor_green.json --study-dir /research/standalone-vortex
```

完整镜像支持 DeepSeek＋RAG。把 .env.example 复制到本地 .env，填 DEEPSEEK_API_KEY。挂载缓存以便多次使用 Qwen 权重。以下命令使用一个未使用过的输出目录：

```powershell
docker run --rm --env-file .env -e HF_HOME=/qwen-cache --mount "type=volume,source=pde-qwen-cache,target=/qwen-cache" --mount "type=bind,source=$runs,target=/research" pde-research-agent python src/research_tutorial_cli.py --question examples/research/question_mixed_heat.txt --auto-run --output /research/standalone-heat
```

如果已有下载完成的 Qwen 权重，可以只读挂载其目录，并设置环境变量 PDE_AGENT_EMBEDDING_MODEL_PATH 指向容器内路径，避免再次下载。使用普通教程适配时，先 --draft 生成方案，经核对后用同一原题和 --confirmed-plan 执行；--auto-run 不会绕过人工审核。详见[研究功能说明](research.md)。

## 已装 OpenFOAM 的 Linux

加载 Foundation OpenFOAM v10 环境后，在 Python 3.12 虚拟环境安装 requirements-research.txt。若需要检索，再安装 CPU 版 PyTorch 2.5.1 和 requirements-research-rag.txt。圆盘网格分支用 Gmsh，需系统提供其 OpenGL 依赖（如 libGLU）。从仓库根目录运行 python src/research_cli.py --help 或 python src/research_tutorial_cli.py --help。

## 独立模块的职责

- research_retrieval.py 直接用 Qwen 编码、FAISS 检索。为确保向量和教程能逐行对上，research-rows.json 按原预构建索引的行顺序导出；运行时核对索引摘要和记录数，不需要 LangChain 或 pickle。Foundation v10 教程目录仍由 OpenFOAM 安装提供。
- research_native_runner.py 直接启动受支持的本地求解器，独立记录退出码、超时和 OpenFOAM 结束标记；原来的终止时刻和字段验收仍分别保留在算例适配器。
- 报告格式、多轮归档和自定义算例入库沿用原研究模块。旧 Foam-Agent 入口留在源码仓库供兼容，独立镜像不复制它的运行代码。
