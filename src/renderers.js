import { N_LOCI } from './constants.js';

const esc = (value) => String(value).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
const svg = (width, height, label, content) => `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(label)}"><title>${esc(label)}</title>${content}</svg>`;
const text = (x, y, value, extra = '') => `<text x="${x}" y="${y}" ${extra}>${esc(value)}</text>`;

export function spectrumSvg(spectrum) {
  if (spectrum.flat) return svg(640, 240, 'Flat fitness landscape with no spectral variance', text(320, 120, 'No variance to decompose', 'text-anchor="middle"'));
  const values = spectrum.shares.slice(1, 6); values.push(spectrum.shares.slice(6).reduce((a, b) => a + b, 0));
  let content = '';
  [0, .25, .5, .75, 1].forEach((v) => { const y = 190 - v * 160; content += `<line x1="48" y1="${y}" x2="625" y2="${y}" class="grid"/>${text(42, y + 4, `${v * 100}%`, 'text-anchor="end"')}`; });
  values.forEach((value, i) => { const x = 72 + i * 94; const height = value * 160; content += `<rect x="${x}" y="${190 - height}" width="52" height="${height}" class="order-${Math.min(i + 1, 4)}"/>${text(x + 26, 207, i < 5 ? i + 1 : '6+', 'text-anchor="middle"')}${text(x + 26, Math.max(18, 184 - height), `${(value * 100).toFixed(1)}%`, 'text-anchor="middle" class="value"')}`; });
  return svg(640, 230, 'Epistatic variance by Walsh order', content);
}

export function additiveSvg(a, b, names) {
  const limit = Math.max(1e-9, ...a.m1.map(Math.abs), ...b.m1.map(Math.abs)) * 1.1; let content = `<line x1="42" y1="125" x2="1180" y2="125" class="axis"/>`;
  names.forEach((name, i) => { const x = 58 + i * 75; const ya = a.m1[i] / limit * 90; const yb = b.m1[i] / limit * 90; content += `<rect x="${x}" y="${Math.min(125, 125 - ya)}" width="18" height="${Math.abs(ya)}" class="env-a"/><rect x="${x + 21}" y="${Math.min(125, 125 - yb)}" width="18" height="${Math.abs(yb)}" class="env-b"/>${text(x + 18, 235, name, `transform="rotate(-45 ${x + 18} 235)" text-anchor="end"`)}`; });
  return svg(1200, 290, 'Additive Walsh coefficient for each mutation; striped bars are environment A and solid bars environment B', content);
}

function heatColor(value, limit) { const t = Math.min(1, Math.abs(value / limit)); const from = [242, 240, 234]; const to = value < 0 ? [36, 89, 142] : [180, 83, 31]; return `rgb(${from.map((v, i) => Math.round(v + (to[i] - v) * t)).join(',')})`; }
export function interactionSvg(spectrum, names, limit) {
  let content = '';
  for (let a = 0; a < N_LOCI; a += 1) { content += text(68, 82 + a * 20, names[a], 'text-anchor="end"'); for (let b = 0; b < N_LOCI; b += 1) content += `<rect x="${72 + b * 20}" y="${68 + a * 20}" width="19" height="19" fill="${a === b ? '#ddd8cc' : heatColor(spectrum.m2[a][b], limit)}"><title>${esc(names[a])} × ${esc(names[b])}: ${spectrum.m2[a][b].toFixed(5)}</title></rect>`; }
  return svg(390, 380, 'Pairwise Walsh interaction matrix', content);
}

export function simulationSvg(replicates, generation) {
  if (!replicates?.some((r) => r.series.length > 1)) return svg(600, 250, 'Wright–Fisher fitness traces', text(300, 125, 'Press Run to start', 'text-anchor="middle"'));
  const colors = ['#125d80','#a44917','#277344','#6d4b83','#007b80','#962e3b','#5d6f12','#9b3277']; let content = '';
  replicates.forEach((rep, r) => { const path = rep.series.map((value, i) => `${i ? 'L' : 'M'}${45 + i / Math.max(1, rep.series.length - 1) * 535},${210 - value * 180}`).join(' '); content += `<path d="${path}" fill="none" stroke="${colors[r]}" stroke-width="2"/>`; });
  content += text(45, 235, 'generation 0') + text(580, 235, `generation ${generation}`, 'text-anchor="end"'); return svg(600, 250, 'Mean population fitness by generation for eight paired replicates', content);
}
