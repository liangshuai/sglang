import fs from 'node:fs';
import path from 'node:path';
import MarkdownIt from 'markdown-it';

const md = new MarkdownIt({html: false, linkify: false});
const book = JSON.parse(fs.readFileSync('book.json', 'utf8'));
const out = 'dist';
const slug = id => 'chapter-' + id + '.html';
const escape = s => md.utils.escapeHtml(String(s));
const chapters = book.chapters.map(([id, title, summary]) => {
  if (!/^\d{2}$/.test(id)) throw Error('Invalid chapter ID: ' + id);
  const file = path.join('chapters', id + '.md');
  return {id, title, summary, body: fs.existsSync(file) ? fs.readFileSync(file, 'utf8') : null};
});
const done = chapters.filter(ch => ch.body !== null);
if (new Set(chapters.map(ch => ch.id)).size !== chapters.length ||
    done.some((ch, index) => ch.id !== chapters[index].id)) throw Error('Invalid editorial order');
for (const ch of done) {
  if (ch.body.split(/\r?\n/)[0] !== '# ' + ch.title) throw Error('Wrong title: ' + ch.id);
}
const list = (items, current, full = false) => '<ol class="chapters">' + items.map(ch =>
  '<li><span class="num">' + escape(ch.id) + '</span><div>' +
  (ch.body === null ? '<span>' + escape(ch.title) + '</span><small class="pending">待写</small>'
    : '<a href="' + slug(ch.id) + '"' + (ch.id === current ? ' aria-current="page"' : '') + '>' +
      escape(ch.title) + '</a>') +
  (full ? '<p>' + escape(ch.summary) + '</p>' : '') + '</div></li>').join('') + '</ol>';
const source = 'https://github.com/sgl-project/sglang/tree/' + book.commit;
function render(title, current, content, pager = '') {
  return '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">' +
    '<meta name="viewport" content="width=device-width, initial-scale=1">' +
    '<meta name="description" content="从传统软件开发出发，学懂大模型推理与 SGLang 源码。">' +
    '<title>' + escape(title) + (current ? ' · ' + escape(book.title) : '') +
    '</title><link rel="stylesheet" href="assets/book.css"></head><body>' +
    '<a class="skip" href="#main">跳到正文</a><header><div class="top"><a class="brand" href="index.html">' +
    escape(book.title) + '</a><a class="ref" href="' + source + '">源码基线 ' +
    escape(book.tag) + '</a><a class="ref" href="https://github.com/liangshuai/sglang">书稿仓库</a></div></header>' +
    '<div class="layout"><aside><nav aria-label="已发布章节"><h2>连载目录</h2><a href="index.html">全书导览</a>' +
    list(done, current) + '</nav></aside><main id="main" tabindex="-1">' + content + pager +
    '<footer>非官方读码笔记 · 源码固定到 <a href="' + source + '">' + escape(book.commit.slice(0, 7)) + '</a></footer>' +
    '</main></div></body></html>\n';
}
fs.rmSync(out, {recursive: true, force: true});
fs.mkdirSync(path.join(out, 'assets'), {recursive: true});
fs.copyFileSync('assets/book.css', path.join(out, 'assets', 'book.css'));
fs.cpSync('assets/figures', path.join(out, 'assets', 'figures'), {recursive: true});
fs.writeFileSync(path.join(out, '.nojekyll'), '');
fs.writeFileSync(path.join(out, 'book-state.json'),
  JSON.stringify({sourceCommit: book.commit, chapters: done.map(ch => ch.id)}, null, 2) + '\n');
const partNames = ['从外面看一条请求', '模型怎样在 SGLang 里执行', '调度与显存', 'GPU 执行', '控制输出与加速生成', '扩展能力', '分布式与生产'];
const slices = [chapters.slice(0, 6), chapters.slice(6, 11), chapters.slice(11, 20), chapters.slice(20, 22), chapters.slice(22, 27), chapters.slice(27, 31), chapters.slice(31)];
const home = '<section class="hero"><p class="eyebrow">给传统开发者的推理入门</p><h1>' +
  escape(book.title) + '</h1><p>从启动一个 SGLang 服务、发出一个请求开始，沿着这条请求的路径读懂推理引擎：请求入口、模型执行、调度与显存、GPU 执行优化、约束解码与推测解码、量化与 LoRA、多模态，直到多卡并行、PD 分离与路由。不需要机器学习背景。</p>' +
  (done.length ? '<a class="cta" href="' + slug(done[0].id) + '">阅读第 1 章</a>' : '') +
  '<span class="progress">已发布 ' + done.length + ' / ' + chapters.length + ' 章</span></section>' +
  '<section class="toc"><h2>全书目录</h2>' + slices.map((items, i) =>
    '<h3>第 ' + (i + 1) + ' 部 · ' + partNames[i] + '</h3>' + list(items, null, true)).join('') + '</section>';
fs.writeFileSync(path.join(out, 'index.html'), render(book.title, null, home));
for (const [index, ch] of done.entries()) {
  const prev = index === 0 ? '<a href="index.html">全书目录</a>' :
    '<a href="' + slug(done[index - 1].id) + '">← 上一章</a>';
  const next = done[index + 1] ? '<a href="' + slug(done[index + 1].id) + '">下一章 →</a>' :
    '<span>' + (chapters[index + 1] ? '下一章：' + escape(chapters[index + 1].title) + '（待写）' : '全书完') + '</span>';
  const content = '<article><p class="eyebrow">第 ' + Number(ch.id) + ' 章</p>' + md.render(ch.body) + '</article>';
  fs.writeFileSync(path.join(out, slug(ch.id)), render(ch.title, ch.id, content,
    '<nav class="pager" aria-label="章节翻页">' + prev + next + '</nav>'));
}
console.log('Built index + ' + done.length + ' chapter(s)');
