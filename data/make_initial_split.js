// Select a reproducible cruise-held-out test set for the absorption CVAE.
const fs = require('fs');
const path = require('path');
const root = __dirname;
const input = path.join(root, 'combined_optics/masked/optics_masked.csv');
function readCsv(file) {
  const data = fs.readFileSync(file, 'utf8');
  const rows = []; let row = []; let cell = ''; let quoted = false;
  for (let i = 0; i < data.length; i++) {
    const ch = data[i];
    if (quoted) {
      if (ch === '"' && data[i + 1] === '"') { cell += '"'; i++; }
      else if (ch === '"') quoted = false;
      else cell += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ',') { row.push(cell); cell = ''; }
    else if (ch === '\n') { row.push(cell); rows.push(row); row = []; cell = ''; }
    else if (ch !== '\r') cell += ch;
  }
  if (cell || row.length) { row.push(cell); rows.push(row); }
  const header = rows.shift();
  return rows.map(cells => Object.fromEntries(header.map((key, i) => [key, cells[i]])));
}
const eligible = readCsv(input).filter(row =>
  ['II', 'III'].includes(row.jerlov_type) && row.jerlov_quality === 'strict'
  && row.cruise_known === '1');
const groups = new Map();
for (const row of eligible) {
  if (!groups.has(row.cruise_group)) groups.set(row.cruise_group, []);
  groups.get(row.cruise_group).push(row);
}
const names = [...groups.keys()].sort();
let seed = 20261214;
function random() {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return seed / 4294967296;
}
function count(rows, type, source) {
  return rows.filter(row => row.jerlov_type === type &&
    (!source || row.source === source)).length;
}
let best = null;
for (let trial = 0; trial < 100000; trial++) {
  const heldOut = new Set(names.filter(name => name !== 'jes9906' && random() < .2));
  const test = eligible.filter(row => heldOut.has(row.cruise_group));
  const nII = count(test, 'II'); const nIII = count(test, 'III');
  const whII = count(test, 'II', 'Williamson-Hollins');
  const whIII = count(test, 'III', 'Williamson-Hollins');
  if (heldOut.size < 8 || heldOut.size > 16 || whII < 2 || whIII < 2 ||
      nII < 20 || nIII < 15) continue;
  const score = ((nII - 27) / 27) ** 2 + ((nIII - 19) / 19) ** 2
    + ((whII - 2.5) / 3) ** 2 + ((whIII - 2) / 2) ** 2
    + ((heldOut.size - 12) / 12) ** 2;
  if (!best || score < best.score) best = {heldOut, score};
}
if (!best) throw new Error('No split meets the grouped balance checks');
const header = 'sample_id,source,jerlov_type,cruise_group,split';
const lines = eligible.map(row => [row.sample_id, row.source, row.jerlov_type,
  row.cruise_group, best.heldOut.has(row.cruise_group) ? 'test' : 'train_dev'].join(','));
fs.writeFileSync(path.join(root, 'initial_cvae_split.csv'), [header, ...lines].join('\n') + '\n');
const counts = {};
for (const split of ['train_dev', 'test']) {
  const rows = eligible.filter(row => (best.heldOut.has(row.cruise_group) ? 'test' : 'train_dev') === split);
  counts[split] = {records: rows.length,
    cruises: new Set(rows.map(row => row.cruise_group)).size,
    II: count(rows, 'II'), III: count(rows, 'III'),
    NOMAD_II: count(rows, 'II', 'NOMAD'), NOMAD_III: count(rows, 'III', 'NOMAD'),
    WH_II: count(rows, 'II', 'Williamson-Hollins'),
    WH_III: count(rows, 'III', 'Williamson-Hollins')};
}
fs.writeFileSync(path.join(root, 'initial_cvae_split_summary.json'),
  JSON.stringify({rule: 'Strict II and III with cruise IDs. Entire cruise groups held out.',
    seed: 20261214, train_development_use: 'Grouped cross-validation on training cruises only',
    held_out_cruises: [...best.heldOut].sort(), counts}, null, 2) + '\n');
console.log(JSON.stringify(counts, null, 2));
