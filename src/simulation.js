import { N_LOCI } from './constants.js';

export function makeRng(seed) {
  let state = seed >>> 0 || 1;
  return () => { state ^= state << 13; state >>>= 0; state ^= state >>> 17; state ^= state << 5; state >>>= 0; return state / 4294967296; };
}

export function binomial(n, p, random) {
  if (n <= 0 || p <= 0) return 0;
  if (p >= 1) return n;
  const mean = n * p;
  if (n < 60 || mean < 12 || n * (1 - p) < 12) {
    let count = 0; for (let i = 0; i < n; i += 1) if (random() < p) count += 1; return count;
  }
  const deviation = Math.sqrt(mean * (1 - p));
  const z = Math.sqrt(-2 * Math.log(Math.max(random(), 1e-12))) * Math.cos(2 * Math.PI * random());
  return Math.max(0, Math.min(n, Math.round(mean + deviation * z)));
}

export function poisson(lambda, random) {
  if (lambda <= 0) return 0;
  if (lambda < 30) {
    const limit = Math.exp(-lambda); let k = 0; let product = 1;
    do { k += 1; product *= random(); } while (product > limit && k < 10000);
    return k - 1;
  }
  const z = Math.sqrt(-2 * Math.log(Math.max(random(), 1e-12))) * Math.cos(2 * Math.PI * random());
  return Math.max(0, Math.round(lambda + Math.sqrt(lambda) * z));
}

export function newReplicate(seed, populationSize) {
  return { random: makeRng(seed), genotypes: [0], counts: [populationSize], path: [0], series: [], dominant: 0, meanFitness: 0 };
}

export function populationSize(rep) { return rep.counts.reduce((sum, count) => sum + count, 0); }

export function stepReplicate(rep, fitness, codeToRow, options) {
  const { populationSize: size, mutationRate, generations = 1, sample = true } = options;
  for (let generation = 0; generation < generations; generation += 1) {
    const weights = rep.genotypes.map((code, i) => rep.counts[i] * Math.max(fitness[codeToRow[code]], 1e-12));
    let total = weights.reduce((a, b) => a + b, 0); let remaining = size; let rest = total;
    const genotypes = []; const counts = [];
    for (let i = 0; i < weights.length && remaining > 0; i += 1) {
      const draw = i === weights.length - 1 ? remaining : binomial(remaining, Math.min(1, weights[i] / rest), rep.random);
      if (draw) { genotypes.push(rep.genotypes[i]); counts.push(draw); }
      remaining -= draw; rest -= weights[i];
    }
    if (remaining) { if (counts.length) counts[0] += remaining; else { genotypes.push(rep.genotypes[0]); counts.push(remaining); } }
    const events = poisson(size * N_LOCI * mutationRate, rep.random);
    for (let event = 0; event < events; event += 1) {
      const target = rep.random() * size; let running = 0; let picked = -1;
      for (let i = 0; i < counts.length; i += 1) { running += counts[i]; if (target < running) { picked = i; break; } }
      if (picked < 0 || counts[picked] <= 0) continue;
      const mutant = genotypes[picked] ^ (1 << ((rep.random() * N_LOCI) | 0)); counts[picked] -= 1;
      const existing = genotypes.indexOf(mutant);
      if (existing >= 0) counts[existing] += 1; else { genotypes.push(mutant); counts.push(1); }
    }
    rep.genotypes = genotypes.filter((_, i) => counts[i] > 0);
    rep.counts = counts.filter((count) => count > 0);
  }
  let best = 0; let bestCount = -1; let weighted = 0;
  rep.counts.forEach((count, i) => { weighted += count * fitness[codeToRow[rep.genotypes[i]]]; if (count > bestCount) { best = i; bestCount = count; } });
  rep.meanFitness = weighted / size;
  const dominant = rep.genotypes[best]; if (dominant !== rep.dominant) { rep.dominant = dominant; rep.path.push(dominant); }
  if (sample) rep.series.push(rep.meanFitness);
  return rep;
}
