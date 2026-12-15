import { describe, expect, it } from 'vitest';
import { analyze, fitness, fwht, grayGridIndex, invGray, lowPass, makeCodeToRow, orderTable, populationStats } from '../src/numerics.js';
import { makeRng, newReplicate, populationSize, stepReplicate } from '../src/simulation.js';

describe('fitness landscape numerics', () => {
  it('evaluates the thermodynamic occupancy equation', () => {
    const result = fitness(new Float32Array([2e8]), [new Float32Array([3e8]),new Float32Array([0]),new Float32Array([0]),new Float32Array([0])],[1e-8,0,0,0]);
    expect(result[0]).toBeCloseTo(2 / 6, 6);
  });
  it('maps every genotype to its row and counts peaks', () => {
    const codes = Uint16Array.from({length:32768},(_,i)=>32767-i); const map = makeCodeToRow(codes);
    expect(map[0]).toBe(32767); expect(populationStats(Float32Array.from(codes),codes,map).peaks).toBe(1);
  });
  it('reconstructs Walsh data and obeys Parseval', () => {
    const values = Float64Array.from({length:32768},(_,i)=>3 + ((i & 1) ? 2 : -2)); const transformed = fwht(values.slice()); fwht(transformed); transformed.forEach((value,i)=>expect(value / 32768).toBeCloseTo(values[i],8));
    const spectrum = analyze(values,Uint16Array.from({length:32768},(_,i)=>i),orderTable()); expect(spectrum.shares[1]).toBeCloseTo(1,10); expect(spectrum.variance).toBeCloseTo(4,10);
  });
  it('low-pass preserves additive landscapes exactly', () => {
    const codes=Uint16Array.from({length:32768},(_,i)=>i); const values=Float32Array.from(codes,(i)=>1+((i&1)?0.4:-0.4)); expect([...lowPass(values,codes,1)]).toEqual([...values]);
  });
  it('builds a Gray-code bijection with adjacent one-bit changes', () => {
    const codes=Uint16Array.from({length:32768},(_,i)=>i); const index=grayGridIndex(codes); expect(new Set(index).size).toBe(32768); for(let x=0;x<255;x++){const a=index[x],b=index[x+1]; expect((a^b)&((a^b)-1)).toBe(0);} expect(invGray(0b110)).toBe(4);
  });
});

describe('Wright–Fisher simulation', () => {
  it('is deterministic and conserves population size', () => {
    const fitnessValues=Float32Array.from({length:32768},(_,i)=>0.2+(i/32768)*0.7); const map=Uint16Array.from({length:32768},(_,i)=>i); const options={populationSize:1000,mutationRate:1e-4,generations:12};
    const a=newReplicate(12345,1000),b=newReplicate(12345,1000); stepReplicate(a,fitnessValues,map,options); stepReplicate(b,fitnessValues,map,options); expect(a.genotypes).toEqual(b.genotypes); expect(a.counts).toEqual(b.counts); expect(populationSize(a)).toBe(1000);
  });
  it('seeded RNG repeats',()=>{const a=makeRng(9),b=makeRng(9);expect([a(),a(),a()]).toEqual([b(),b(),b()]);});
});
