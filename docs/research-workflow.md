# 单入口 OpenFOAM 研究流程

用同一个命令提交原题、研究目录和计算预算。每次首轮都由 DeepSeek 设计；精确匹配的旧方案作为模型参考，不跳过规划。首轮只有规划阶段联网并注入 API Key，实算、核验与归档断网完成。启动脚本不执行模型生成的命令。

```powershell
docker build --platform linux/amd64 -f docker/Dockerfile.standalone -t pde-research-agent:workflow .
python scripts/run_research_workflow.py --question examples/research/question_mixed_heat.txt --study D:/pde-results/heat-study --cell-updates 500000 --model-env .env
```

完整镜像首次检索需要 Qwen 权重；可用 --qwen-model 指定已下载的本地目录。已有权重镜像也可以通过 --image 指定。研究目录下有：

- study.json、runs/ 和 revisions/：归档每轮结论及累计报告，保留原题与父运行。
- openfoam-cases/：通过验收的自定义方案；旧配置可供 DeepSeek 参考，每次仍有独立设计与实算记录。
- .workflow/：各次提问的流程票据，记录路由、预算、草案和运行状态。运行失败时，尝试和证据仍可检查。

## 教程确认与续算

如果题目走已有教程路径，启动脚本输出票据和草案位置后停在求解前。确认原题、结构化条件与教程无误后，用同一个入口继续，例如：

```powershell
python scripts/run_research_workflow.py --study D:/pde-results/periodic-study --resume '<票据ID>' --approve-tutorial
```

在命令中另加 --followup 可以显式请求 DeepSeek 设计追加实验，并继续提供 --model-env 或在环境中设置 DEEPSEEK_API_KEY。只要仍有预算内的候选动作，每轮都向 DeepSeek 请求方案；模型不可用或输出未通过校验时保留日志并停止，不自动改走规则。续算容器只运行类型校验过的内置求解工具。自动续算目前覆盖经确认的二维周期流动，诊断从独立重跑的 Euler 基线开始，其成本也计入预算。每个验收通过的续算轮次都会按父子关系归档；各项诊断试跑和决策仍在票据下保留。热扩散与周期标量可用同一个研究目录提交更改后的原题来做多轮对照。

此入口的自动算例合成范围是能够独立核对的热扩散与周期标量；统一入口另支持[三维周期 ABC 涡](../examples/research/question_abc_3d.txt)的首轮实算。该分支按原题独立核对方程族、无外力、周期边界、等幅初值、黏度、立方网格、时步和终时；确认后生成三维终态场图与累计报告。通用三维流、非周期流及两相问题继续使用既有入口。等待审核不等于题目已经运行。相邻网格或时间设置下的场差不能直接解释为真解误差。

## 评测口径

教程评测先标注预期教程和方案用途；硬条件不匹配时，即使向量得分高，也不能判可执行。续算评测用相同的 cell-update 上限，候选试跑计入预算，解析参考只用于事后评分。原有 20 题可以重放保存的模型草案和数值设计，配合独立容器真实计算，不需要再次支付模型调用成本。
