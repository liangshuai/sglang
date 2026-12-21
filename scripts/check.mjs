import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';

const book = JSON.parse(fs.readFileSync('book.json', 'utf8'));
const state = JSON.parse(fs.readFileSync('dist/book-state.json', 'utf8'));
assert.equal(state.sourceCommit, book.commit);
assert.ok(state.chapters.length > 0);
assert.deepEqual(state.chapters, book.chapters.slice(0, state.chapters.length).map(ch => ch[0]));
const files = fs.readdirSync('dist').filter(f => f.endsWith('.html'));
assert.equal(files.length, state.chapters.length + 1);
for (const file of files) {
  const html = fs.readFileSync(path.join('dist', file), 'utf8');
  assert.match(html, /<html lang="zh-CN">/);
  assert.equal([...html.matchAll(/<h1>/g)].length, 1);
  for (const [, url] of html.matchAll(/href="([^"]+)"/g)) {
    if (!/^(https?:|#)/.test(url)) {
      assert.ok(fs.existsSync(path.join('dist', url)), file + ': ' + url);
    }
  }
  if (file === 'index.html') continue;
  const figures = [...html.matchAll(/<img src="(assets\/figures\/[\w-]+\.svg)" alt="([^"]+)"/g)];
  assert.ok(figures.length, file + ' lacks a local SVG teaching diagram with alt text');
  for (const [, src] of figures) {
    const svg = fs.readFileSync(path.join('dist', src), 'utf8');
    assert.match(svg, /<svg[^>]+viewBox="[^"]+"/, src + ' needs a responsive viewBox');
  }
  const anchors = [...html.matchAll(/https:\/\/github\.com\/sgl-project\/sglang\/blob\/([^/]+)\/([^"#]+)#L(\d+)(?:-L(\d+))?/g)];
  assert.ok(anchors.length, file + ' lacks a pinned source anchor');
  for (const [, ref, sourceFile, lo, hi = lo] of anchors) {
    assert.equal(ref, book.commit);
    assert.ok(+lo >= 1 && +hi >= +lo, sourceFile + ': invalid line span');
    if (process.env.SGLANG_SOURCE) {
      const body = execFileSync('git', ['-C', process.env.SGLANG_SOURCE, 'show', ref + ':' + sourceFile], {encoding: 'utf8', maxBuffer: 32 * 1024 * 1024});
      assert.ok(body.trimEnd().split('\n').length >= +hi, sourceFile + ': no such lines');
    }
  }
}
console.log(files.length + ' pages: structure, internal links and pinned source anchors OK');
