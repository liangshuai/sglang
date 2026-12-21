import assert from 'node:assert/strict';

const vocab = ['预计', '周五', '周六', '送达', '⟨结束⟩'];
const stop = 4;
const scores = {
  '0': [0, 8, 3, 0, 0],
  '0,1': [0, 0, 0, 9, 1],
  '0,2': [0, 0, 0, 1, 9],
  '0,1,3': [0, 0, 0, 0, 9],
};

function run({limit = 10, forceFirst} = {}) {
  const prefix = [0];
  const trace = [];
  const finish = reason => ({text: prefix.map(id => vocab[id]).join(''), reason, trace});
  for (let step = 0; step < limit; step++) {
    const row = scores[prefix.join(',')];
    assert.ok(row, 'Teaching table has no row for ' + prefix.join(','));
    const chosen = step === 0 && forceFirst !== undefined
      ? forceFirst : row.indexOf(Math.max(...row));
    trace.push(chosen);
    if (chosen === stop) return finish('结束符');
    prefix.push(chosen);
  }
  return finish('步数上限');
}
const results = [run(), run({forceFirst: 2}), run({limit: 1})];
if (process.argv.includes('--self-test')) {
  assert.deepEqual(results, [
    {text: '预计周五送达', reason: '结束符', trace: [1, 3, 4]},
    {text: '预计周六', reason: '结束符', trace: [2, 4]},
    {text: '预计周五', reason: '步数上限', trace: [1]},
  ]);
  console.log('OK: greedy selection, alternate prefix and step budget');
} else {
  for (const r of results) console.log(r.text + ' | ' + r.reason);
}
