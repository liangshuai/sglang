# SGLang 源码解析

给有传统软件开发经验、但没有大模型背景的读者写的中文开源技术书。从启动一个 SGLang 服务、发出一个请求讲起，沿这条请求读完入口、生成循环、分词、聊天模板与流式输出（第 1–6 章），再深入模型执行、调度与显存、GPU 执行、约束解码与推测解码、量化与 LoRA、多模态和分布式部署。非 SGLang 官方文档。

- 在线阅读：[GitHub Pages](https://liangshuai.github.io/sglang/)，导航栏可下载 PDF 和 EPUB。
- 源码基线：[SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0)，提交 `168f85b3a1d85935da845cef2dd7fdd777329db1`。
- 书稿：`chapters/NN.md`；目录与分部：`book.json`；构建配置：`_quarto.yml`；插图：`assets/figures/`；实验：`examples/`。目录中的“待写”不算完成。

## 构建

书用 [Quarto](https://quarto.org/) 构建，一份 Markdown 同时输出网页、PDF 和 EPUB。

```sh
SGLANG_SOURCE=/path/to/sglang-src npm run check   # 书稿检查，只需要 Node.js 20+ 和 Python 3
pip install quarto-cli==1.11.10                     # 版本与 .github/workflows/book.yml 一致
quarto preview                                      # 本地预览网页
quarto render && npm run check:output               # 输出网页、PDF、EPUB 到 _book/ 并检查
```

出 PDF 需要 XeLaTeX、中文宏包、Noto CJK 字体和 `rsvg-convert`。Ubuntu 上：

```sh
sudo apt-get install texlive-xetex texlive-lang-chinese texlive-latex-recommended texlive-latex-extra \
  texlive-fonts-recommended lmodern librsvg2-bin fonts-noto-cjk poppler-utils
```

## 发布

`.github/workflows/book.yml` 在每个 pull request 上构建并检查全书；合并到 `main` 后自动部署到 GitHub Pages。仓库的 Settings → Pages → Build and deployment → Source 需要设为 GitHub Actions。

写作、核对与发布规范见 [AGENTS.md](AGENTS.md)（`CLAUDE.md` 是它的软链接）。
