import { ACE_CONC, N_LOCI, SIZE } from './constants.js';

export function fitness(kaAce, antibodies, concentrations, out = new Float32Array(kaAce.length)) {
  for (let i = 0; i < kaAce.length; i += 1) {
    const h = ACE_CONC * kaAce[i];
    let blocked = 0;
    for (let k = 0; k < antibodies.length; k += 1) blocked += concentrations[k] * antibodies[k][i];
    out[i] = h / (1 + h + blocked);
  }
  return out;
}

export function makeCodeToRow(codes) {
  const map = new Uint16Array(SIZE);
  for (let i = 0; i < codes.length; i += 1) map[codes[i]] = i;
  return map;
}

export function populationStats(values, codes, codeToRow = makeCodeToRow(codes)) {
  let sum = 0;
  let max = -Infinity;
  let peaks = 0;
  for (const value of values) { sum += value; max = Math.max(max, value); }
  for (let row = 0; row < values.length; row += 1) {
    const code = codes[row];
    let peak = true;
    for (let locus = 0; locus < N_LOCI; locus += 1) {
      if (values[codeToRow[code ^ (1 << locus)]] > values[row]) { peak = false; break; }
    }
    if (peak) peaks += 1;
  }
  return { mean: sum / values.length, max, peaks };
}

export function orderTable(size = SIZE) {
  const table = new Uint8Array(size);
  for (let i = 1; i < size; i += 1) table[i] = table[i >> 1] + (i & 1);
  return table;
}

export function fwht(values) {
  for (let width = 1; width < values.length; width <<= 1) {
    for (let start = 0; start < values.length; start += width << 1) {
      for (let i = start; i < start + width; i += 1) {
        const a = values[i]; const b = values[i + width];
        values[i] = a + b; values[i + width] = a - b;
      }
    }
  }
  return values;
}

export function analyze(values, codes, orders = orderTable(values.length)) {
  const size = values.length;
  const cube = new Float64Array(size);
  for (let i = 0; i < size; i += 1) cube[codes[i]] = values[i];
  fwht(cube);
  const inv = 1 / size;
  const bins = new Float64Array(N_LOCI + 1);
  let variance = 0;
  for (let i = 1; i < size; i += 1) {
    const coefficient = cube[i] * inv;
    const power = coefficient * coefficient;
    bins[orders[i]] += power; variance += power;
  }
  if (!(variance > 0)) return { flat: true, shares: null, mean: 0, variance: 0, m1: null, m2: null };
  const shares = Array(N_LOCI + 1).fill(0);
  let mean = 0;
  for (let k = 1; k <= N_LOCI; k += 1) { shares[k] = bins[k] / variance; mean += k * shares[k]; }
  const bit = (locus) => 1 << (N_LOCI - 1 - locus);
  const m1 = Array.from({ length: N_LOCI }, (_, locus) => cube[bit(locus)] * inv);
  const m2 = Array.from({ length: N_LOCI }, () => Array(N_LOCI).fill(0));
  for (let a = 0; a < N_LOCI; a += 1) for (let b = a + 1; b < N_LOCI; b += 1) {
    m2[a][b] = m2[b][a] = cube[bit(a) | bit(b)] * inv;
  }
  return { flat: false, shares, mean, variance, m1, m2 };
}

export function lowPass(values, codes, maxOrder, orders = orderTable(values.length)) {
  if (maxOrder >= N_LOCI) return new Float32Array(values);
  const cube = new Float64Array(values.length);
  for (let i = 0; i < values.length; i += 1) cube[codes[i]] = values[i];
  fwht(cube);
  for (let i = 1; i < cube.length; i += 1) if (orders[i] > maxOrder) cube[i] = 0;
  fwht(cube);
  const result = new Float32Array(values.length);
  for (let i = 0; i < values.length; i += 1) result[i] = cube[codes[i]] / values.length;
  return result;
}

export function invGray(value) {
  let result = value;
  result ^= result >> 1; result ^= result >> 2; result ^= result >> 4; result ^= result >> 8;
  return result;
}

export function grayGridIndex(codes) {
  const index = new Uint16Array(codes.length);
  const seen = new Uint8Array(codes.length);
  for (let row = 0; row < codes.length; row += 1) {
    const code = codes[row];
    const cell = invGray((code >> 8) & 0x7f) * 256 + invGray(code & 0xff);
    if (seen[cell]) throw new Error('Gray grid is not a bijection');
    seen[cell] = 1; index[cell] = row;
  }
  return index;
}

export function toGrid(values, index) {
  return Array.from({ length: 128 }, (_, y) => Array.from({ length: 256 }, (_, x) => values[index[y * 256 + x]]));
}
