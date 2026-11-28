# 上传到自己的 GitHub 仓库

1. 解压 `PDE-Research-Agent-GitHub.zip`（或者直接使用同名交付目录）。打开里面能看到 `README.md`、`src` 和 `docs` 的那层。
2. 在 GitHub 创建一个**空仓库**，例如 `PDE-Research-Agent`。先不要勾选初始化 README、许可证或 .gitignore。
3. 在源码目录的 PowerShell 执行下面的命令。把示例地址换成你的空仓库地址。

```powershell
git init -b main
git add .
git status --short
git commit -m "Initial release of PDE Research Agent"
git remote add origin https://github.com/YOUR-NAME/PDE-Research-Agent.git
git push -u origin main
```

看到的文件应是源码、示例、测试和默认语料。不要把本地 `.env`、运行结果或私有报告放进公开仓库。保留 `LICENSE` 和 `THIRD_PARTY_NOTICES.md`。ZIP 用于传输，上传源码时应提交解压后的内容。
