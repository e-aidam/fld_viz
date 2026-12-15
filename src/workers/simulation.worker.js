import { WF_SEEDS } from '../constants.js';
import { makeCodeToRow } from '../numerics.js';
import { newReplicate, stepReplicate } from '../simulation.js';

let state = { running: false, generation: 0, revision: 0 };
let timer;
function snapshots(replicates) { return replicates.map(({ genotypes, counts, path, series, dominant, meanFitness }) => ({ genotypes, counts, path, series, dominant, meanFitness })); }
function emit(type = 'progress') { self.postMessage({ type, revision: state.revision, generation: state.generation, a: snapshots(state.a), b: snapshots(state.b) }); }
function reset(message) {
  clearTimeout(timer); state = { ...state, ...message, running: false, generation: 0, codeToRow: makeCodeToRow(message.codes ?? state.codes) };
  state.codes = message.codes ?? state.codes; state.a = WF_SEEDS.map((seed) => newReplicate(seed, state.populationSize)); state.b = WF_SEEDS.map((seed) => newReplicate(seed, state.populationSize));
  state.a.forEach((rep) => stepReplicate(rep, state.fitnessA, state.codeToRow, { populationSize: state.populationSize, mutationRate: state.mutationRate, generations: 0 }));
  state.b.forEach((rep) => stepReplicate(rep, state.fitnessB, state.codeToRow, { populationSize: state.populationSize, mutationRate: state.mutationRate, generations: 0 })); emit('reset');
}
function tick() {
  if (!state.running) return;
  const generations = Math.min(8, state.limit - state.generation);
  state.a.forEach((rep) => stepReplicate(rep, state.fitnessA, state.codeToRow, { populationSize: state.populationSize, mutationRate: state.mutationRate, generations }));
  state.b.forEach((rep) => stepReplicate(rep, state.fitnessB, state.codeToRow, { populationSize: state.populationSize, mutationRate: state.mutationRate, generations }));
  state.generation += generations; emit();
  if (state.generation >= state.limit) { state.running = false; emit('complete'); } else timer = setTimeout(tick, 0);
}
self.onmessage = ({ data: message }) => {
  try {
    if (message.type === 'initialize' || message.type === 'reset' || message.type === 'update-environment') reset(message);
    else if (message.type === 'run') { state.running = true; tick(); }
    else if (message.type === 'pause') { state.running = false; clearTimeout(timer); emit('paused'); }
  } catch (error) { self.postMessage({ type: 'error', revision: message.revision, message: error.message }); }
};
