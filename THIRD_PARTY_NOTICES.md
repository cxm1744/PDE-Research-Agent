# 来源与许可证

- 本项目基于 [csml-rpi/Foam-Agent](https://github.com/csml-rpi/Foam-Agent) 开发。
  原项目版权与 MIT 许可见 [LICENSE](LICENSE)，随包保留 [Foam-Agent 文档](README.foam-agent.md)。
  本地打包时的 Git 基准提交为 `ac1b19ee7b800be26ad6970974df66f39b861b9e`；发布包也包含打包时的研究功能修改。
- 默认检索语料和向量索引来自 Foundation OpenFOAM v10 教程。涉及 OpenFOAM 原始材料的部分保留其相应版权与许可证；
  [OpenFOAM-10 源码及教程](https://github.com/OpenFOAM/OpenFOAM-10)、[v10 发布说明](https://openfoam.org/version/10/)及
  [OpenFOAM GPL 许可证文本](licenses/OpenFOAM-10-COPYING)可用于查阅对应来源。
- Qwen3-Embedding-0.6B 模型权重不在本包内；构建时按 Dockerfile 固定版本下载。
  模型及其许可证见 [Qwen3-Embedding-0.6B 模型页](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)。
- DeepSeek 通过 API 调用。此包不包含访问密钥、不包含模型权重，也不包含用户的私有仿真档案。
