import fs from 'node:fs';
import { describe, expect, it } from 'vitest';
import { DEFAULT_A, DEFAULT_B, SIZE } from '../src/constants.js';
import { decodePayload } from '../src/data.js';
import { analyze, fitness, makeCodeToRow, populationStats } from '../src/numerics.js';

describe('generated payload regression',()=>{
  const payload=JSON.parse(fs.readFileSync(new URL('../public/landscape_data.json',import.meta.url),'utf8')); const data=decodePayload(payload);
  it('preserves the public schema and complete cube',()=>{expect(payload.n).toBe(SIZE);expect(payload.fullCube).toBe(true);expect(payload.model).toBe('mohanty');expect(payload.mutations).toHaveLength(15);expect(payload.antibodies).toHaveLength(4);});
  it.each([[DEFAULT_A,0.1636679358,0.9418498278,41,1.6434454378],[DEFAULT_B,0.3418440479,0.9885647893,27,1.2886569066]])('matches representative legacy outputs',(concentrations,mean,max,peaks,meanOrder)=>{const values=fitness(data.kaAce,data.antibodies,concentrations);const stats=populationStats(values,data.codes,makeCodeToRow(data.codes));const spectrum=analyze(values,data.codes);expect(stats.mean).toBeCloseTo(mean,9);expect(stats.max).toBeCloseTo(max,9);expect(stats.peaks).toBe(peaks);expect(spectrum.mean).toBeCloseTo(meanOrder,9);});
});
