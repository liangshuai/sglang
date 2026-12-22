// 书稿检查：目录与构建配置一致、章节标题、插图、交叉引用、相对链接和固定到提交的源码链接。
// 设置 SGLANG_SOURCE 为 SGLang 仓库的本地克隆时，还会核对源码链接的行号在该提交里存在。
// 带 --output 时，再检查 quarto render 的产物：网页、PDF（含中文字体）和 EPUB。
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';

const book = JSON.parse(fs.readFileSync('book.json', 'utf8'));
const ids = book.chapters.map(ch => ch[0]);
ids.forEach((id, i) => assert.equal(id, String(i + 1).padStart(2, '0'), 'book.json: chapter IDs must run 01, 02, ...'));

// 每一部覆盖连续的章，各部首尾相接，覆盖全部章节。
let expectFirst = 1;
for (const [name, first, last] of book.parts) {
  assert.equal(+first, expectFirst, 'book.json: part ' + name + ' must start at chapter ' + expectFirst);
  assert.ok(+last >= +first, 'book.json: part ' + name + ' is empty');
  expectFirst = +last + 1;
}
assert.equal(expectFirst, ids.length + 1, 'book.json: parts must cover every chapter');

// 已写的章必须是目录的前缀：一次只增加最早缺失的一章。
const written = ids.filter(id => fs.existsSync(path.join('chapters', id + '.md')));
assert.ok(written.length > 0, 'no chapters written');
assert.deepEqual(written, ids.slice(0, written.length), 'chapters/ must hold the first N chapters of book.json');

// _quarto.yml 的分部和章节列表与 book.json 一致，只列已写的章。
const quarto = fs.readFileSync('_quarto.yml', 'utf8');
const listed = [...quarto.matchAll(/^\s*-\s*chapters\/(\d{2})\.md\s*$/gm)].map(m => m[1]);
assert.deepEqual(listed, written, '_quarto.yml must list exactly the written chapters, in order');
const partNames = [...quarto.matchAll(/^\s*-\s*part:\s*"([^"]+)"\s*$/gm)].map(m => m[1]);
const expectParts = book.parts.filter(([, first]) => written.includes(first)).map(([name]) => name);
assert.deepEqual(partNames, expectParts, '_quarto.yml parts must match book.json for the written chapters');
quarto.split(/^\s*-\s*part:/m).slice(1).forEach((block, i) => {
  const [, first, last] = book.parts[i];
  for (const [, id] of block.matchAll(/chapters\/(\d{2})\.md/g)) {
    assert.ok(id >= first && id <= last, '_quarto.yml: chapter ' + id + ' is under the wrong part');
  }
});

let anchorCount = 0;
for (const id of written) {
  const file = path.join('chapters', id + '.md');
  const text = fs.readFileSync(file, 'utf8');
  const title = book.chapters[+id - 1][1];
  assert.equal(text.split(/\r?\n/)[0], '# ' + title, file + ': first line must be "# ' + title + '"');

  // 至少一张本地 SVG 或 PNG 插图，带编号用的 #fig- 标签和替代文字。
  const figures = [...text.matchAll(/!\[([^\]]+)\]\((\.\.\/assets\/figures\/[\w-]+\.(?:svg|png))\)\{#(fig-[\w-]+) fig-alt="([^"]+)"\}/g)];
  assert.ok(figures.length, file + ' lacks a local SVG or PNG figure with a #fig- label and fig-alt');
  const labels = new Set(figures.map(f => f[3]));
  for (const [, , src] of figures) {
    const filePath = path.join('chapters', src);
    if (src.endsWith('.svg')) {
      const svg = fs.readFileSync(filePath, 'utf8');
      assert.match(svg, /<svg[^>]+viewBox="[^"]+"/, src + ' needs a viewBox');
    } else {
      const png = fs.readFileSync(filePath);
      assert.ok(png.length >= 33 &&
        png.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10])) &&
        png.readUInt32BE(8) === 13 && png.toString('ascii', 12, 16) === 'IHDR' &&
        png.readUInt32BE(16) > 0 && png.readUInt32BE(20) > 0,
        src + ' needs a valid PNG header with positive dimensions');
    }
  }
  for (const [, label] of text.matchAll(/@(fig-[\w-]+)/g)) {
    assert.ok(labels.has(label), file + ': @' + label + ' has no matching figure in this chapter');
  }

  // 相对链接指向仓库里存在的文件。
  for (const [, url] of text.matchAll(/\]\(([^)\s]+)(?:\s+"[^"]*")?\)/g)) {
    if (/^(https?:|#|mailto:)/.test(url)) continue;
    assert.ok(fs.existsSync(path.join('chapters', url.split('#')[0])), file + ': broken link ' + url);
  }

  // 源码链接固定到 book.json 的提交，行号区间合法；有本地源码时核对行号存在。
  const anchors = [...text.matchAll(/https:\/\/github\.com\/sgl-project\/sglang\/blob\/([^/]+)\/([^)#\s]+)#L(\d+)(?:-L(\d+))?/g)];
  assert.ok(anchors.length, file + ' lacks a pinned source link');
  for (const [, ref, sourceFile, lo, hi = lo] of anchors) {
    assert.equal(ref, book.commit, file + ': source link not pinned to ' + book.commit);
    assert.ok(+lo >= 1 && +hi >= +lo, file + ': ' + sourceFile + ' has an invalid line span');
    if (process.env.SGLANG_SOURCE) {
      const body = execFileSync('git', ['-C', process.env.SGLANG_SOURCE, 'show', ref + ':' + sourceFile],
        {encoding: 'utf8', maxBuffer: 64 * 1024 * 1024});
      assert.ok(body.trimEnd().split('\n').length >= +hi, file + ': ' + sourceFile + ' has no line ' + hi);
    }
    anchorCount++;
  }
}
console.log(written.length + ' chapters: outline, _quarto.yml, titles, figures, links and ' + anchorCount +
  ' source links OK' + (process.env.SGLANG_SOURCE ? ' (line numbers checked)' : ' (set SGLANG_SOURCE to check line numbers)'));

if (process.argv.includes('--output')) {
  const out = '_book';
  assert.ok(fs.existsSync(path.join(out, 'index.html')), 'run quarto render first');
  for (const id of written) {
    const html = fs.readFileSync(path.join(out, 'chapters', id + '.html'), 'utf8');
    assert.match(html, /<html[^>]+lang="zh-Hans"/);
    for (const [, src] of html.matchAll(/<img src="([^"]+)"/g)) {
      if (!/^(https?:|data:)/.test(src)) assert.ok(fs.existsSync(path.join(out, 'chapters', src)), id + '.html: missing image ' + src);
    }
    assert.ok(fs.existsSync(path.join(out, 'chapter-' + id + '.html')), 'missing redirect for old URL chapter-' + id + '.html');
  }
  const pdf = fs.readdirSync(out).find(f => f.endsWith('.pdf'));
  const epub = fs.readdirSync(out).find(f => f.endsWith('.epub'));
  assert.ok(pdf, 'PDF not built');
  assert.ok(epub, 'EPUB not built');
  // PDF 必须嵌入 Noto CJK 字体，章标题和正文能抽出中文，没有缺字。
  const fonts = execFileSync('pdffonts', [path.join(out, pdf)], {encoding: 'utf8'});
  assert.match(fonts, /NotoSerifCJK/, 'PDF body font is not Noto Serif CJK');
  assert.match(fonts, /NotoSansCJK/, 'PDF heading font is not Noto Sans CJK');
  const pdfText = execFileSync('pdftotext', [path.join(out, pdf), '-'], {encoding: 'utf8', maxBuffer: 64 * 1024 * 1024});
  const flat = pdfText.replace(/\s+/g, '');
  for (const id of written) {
    assert.ok(flat.includes('第' + (+id) + '章'), 'PDF lacks the heading 第' + (+id) + '章');
    assert.ok(flat.includes(book.chapters[+id - 1][1].replace(/\s+/g, '').slice(0, 8)), 'PDF lacks the title of chapter ' + id);
  }
  // 正文本身写到了替换字符“\uFFFD”（第 6 章）；PDF 里多出来的就是缺字。
  const count = t => t.split('\uFFFD').length - 1;
  const expected = written.reduce((n, id) => n + count(fs.readFileSync(path.join('chapters', id + '.md'), 'utf8')), 0);
  assert.ok(count(pdfText) <= expected, 'PDF has more replacement characters than the source: a glyph is missing');
  console.log('Output OK: ' + written.length + ' HTML chapters, ' + pdf + ', ' + epub);
}
