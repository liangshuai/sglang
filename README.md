# SGLang 源码解析

给有传统软件开发经验、但没有大模型背景的读者写的中文开源技术书。从启动一个 SGLang 服务、发出一个请求讲起，沿这条请求读完入口、生成循环、分词、聊天模板与流式输出（第 1–6 章），再深入模型计算、调度、显存和 GPU 执行。非 SGLang 官方文档。

- 发布位置：[GitHub Pages](https://liangshuai.github.io/sglang/)
- 源码基线：[SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0)，提交 `168f85b3a1d85935da845cef2dd7fdd777329db1`。
- 书稿：`chapters/NN.md`；顺序：`book.json`；可用于后续章的草稿：`drafts/`；实验：`examples/`。目录中的“待写”不算完成。
- 本地：需要 Node.js 20+、npm 和 Python 3。执行 `npm ci && npm run check`，再执行 `python3 -m http.server 8000 --directory dist`。打开 `http://localhost:8000/`。
- 发布：`main` 保存书稿；`gh-pages` 根目录保存生成的静态站。设置 GitHub Pages 的部署来源为分支 `gh-pages`、目录 `/ (root)`。不在源分支提交 `dist/`。

写作、核对与发布规范见 [AGENTS.md](AGENTS.md)（`CLAUDE.md` 是它的软链接）。
