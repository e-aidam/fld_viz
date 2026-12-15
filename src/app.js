import './styles.css';
import { DEFAULT_A, DEFAULT_B, N_LOCI, SIZE } from './constants.js';
import { buildSliders, wireTabs } from './controls.js';
import { decodePayload } from './data.js';
import { grayGridIndex, toGrid } from './numerics.js';
import { additiveSvg, interactionSvg, simulationSvg, spectrumSvg } from './renderers.js';
import { LatestWorkerClient } from './worker-client.js';

const $ = (id) => document.getElementById(id);
const state = { concentrations: { A: DEFAULT_A.slice(), B: DEFAULT_B.slice() }, results: {}, maxOrder: N_LOCI, view: 'spectrum', simulation: null, simRunning: false };
let payload; let decoded; let gridIndex; let controls; let workerClient; let simulationWorker; let hyperDrawn = false; let pcaDrawn = false; let hyperLinked = false; let pcaLinked = false; let syncingCamera = false;
let plotlyPromise;
function loadPlotly() { plotlyPromise ||= import('plotly.js-dist-min').then((module) => module.default); return plotlyPromise; }

function status(message, error = false) { $('status').textContent = message; $('status').classList.toggle('error', error); }
function layout(titleX, titleY, zRange) { return { paper_bgcolor:'transparent', plot_bgcolor:'transparent', margin:{l:0,r:0,t:10,b:0}, showlegend:false, font:{family:'system-ui',color:'#17221d'}, scene:{ aspectmode:'cube', xaxis:{title:titleX,showticklabels:false}, yaxis:{title:titleY,showticklabels:false}, zaxis:{title:'Fitness F',range:zRange} } }; }
function range(a, b) { let low = Infinity; let high = -Infinity; for (const value of [...a, ...b]) { low = Math.min(low, value); high = Math.max(high, value); } const pad = (high - low) * .05 || .05; return [low - pad, high + pad]; }
function linkCameras(Plotly, first, second) { const link=(source,target)=>$(source).on('plotly_relayout',(event)=>{if(!event['scene.camera']||syncingCamera)return;syncingCamera=true;Plotly.relayout(target,{'scene.camera':event['scene.camera']}).finally(()=>{syncingCamera=false;});});link(first,second);link(second,first); }
function hoverText() { return Array.from(decoded.codes, (code) => { const mutations = payload.mutations.filter((_, locus) => code & (1 << (N_LOCI - 1 - locus))).map((name) => name.replace(/^S:/,'')); return mutations.length ? `${mutations.length} mutations<br>${mutations.join(' · ')}` : 'wild type (Wuhan Hu-1)'; }); }
let hover;
function renderStats(panel) { const result = state.results[panel]; if (!result) return; const cells = $(`stats-${panel.toLowerCase()}`).querySelectorAll('dd'); cells[0].textContent = result.stats.mean.toFixed(4); cells[1].textContent = result.stats.max.toFixed(4); cells[2].textContent = result.stats.peaks.toLocaleString(); cells[3].textContent = result.spectrum.mean.toFixed(3); }
function renderSpectrum() {
  if (!state.results.A || !state.results.B) return;
  for (const panel of ['A','B']) { const result = state.results[panel]; $(`spectrum-${panel.toLowerCase()}`).innerHTML = spectrumSvg(result.spectrum); $(`summary-${panel.toLowerCase()}`).textContent = `Environment ${panel}: mean fitness ${result.stats.mean.toFixed(4)}, maximum ${result.stats.max.toFixed(4)}, ${result.stats.peaks} local peaks, mean epistatic order ${result.spectrum.mean.toFixed(3)}.`; }
  $('additive').innerHTML = additiveSvg(state.results.A.spectrum, state.results.B.spectrum, payload.mutations.map((m) => m.replace(/^S:/,'')));
  let limit = 1e-9; for (const panel of ['A','B']) for (const row of state.results[panel].spectrum.m2) for (const value of row) limit = Math.max(limit, Math.abs(value));
  const names = payload.mutations.map((m) => m.replace(/^S:/,'')); $('heat-a').innerHTML = interactionSvg(state.results.A.spectrum,names,limit); $('heat-b').innerHTML = interactionSvg(state.results.B.spectrum,names,limit);
}
async function renderHypercube() {
  if (!state.results.A || !state.results.B) return;
  const Plotly = await loadPlotly();
  const a = state.results.A.filtered || state.results.A.values; const b = state.results.B.filtered || state.results.B.values; const zr = range(a,b);
  const delta = Float32Array.from(b,(value,i)=>value-a[i]); const limit = Math.max(1e-9,...delta.map(Math.abs)); const deltaGrid = toGrid(delta,gridIndex); const useDelta = $('hyper-color').value === 'delta';
  await Promise.all([['a',a],['b',b]].map(([panel, values])=>Plotly.react(`hyper-${panel}`, [{ type:'surface', z:toGrid(values,gridIndex), surfacecolor:useDelta?deltaGrid:undefined, text:Array.from({length:128},(_,y)=>Array.from({length:256},(_,x)=>hover[gridIndex[y*256+x]])), colorscale:useDelta?'RdBu':'Cividis',reversescale:useDelta,cmin:useDelta?-limit:undefined,cmax:useDelta?limit:undefined,showscale:false,hovertemplate:'%{text}<br>F = %{z:.4f}<extra></extra>' }], layout('8 loci · Gray coded','7 loci · Gray coded',zr), {responsive:true,displayModeBar:false})));
  if (!hyperLinked) { linkCameras(Plotly,'hyper-a','hyper-b'); hyperLinked=true; }
  hyperDrawn = true; const shares = state.results.A.spectrum.shares; const kept = state.maxOrder === 15 ? 1 : shares.slice(1,state.maxOrder+1).reduce((a,b)=>a+b,0); $('retained').textContent = `${(kept*100).toFixed(1)}% of A variance retained`;
}
async function renderPca() {
  if (!state.results.A || !state.results.B) return; const projection = $('projection').value; const zr = range(state.results.A.values,state.results.B.values); const delta=Float32Array.from(state.results.B.values,(value,i)=>value-state.results.A.values[i]); const limit=Math.max(1e-9,...delta.map(Math.abs)); const useDelta=$('pca-color').value==='delta';
  const Plotly = await loadPlotly();
  await Promise.all(['A','B'].map((panel) => { const lower = panel.toLowerCase(); const values = state.results[panel].values; return Plotly.react(`pca-${lower}`, [{type:'scatter3d',mode:'markers',x:decoded.xy[projection].x,y:decoded.xy[projection].y,z:values,text:hover,customdata:delta,hovertemplate:'%{text}<br>F = %{z:.4f}<br>ΔF = %{customdata:.4f}<extra></extra>',marker:{size:1.8,color:useDelta?delta:values,colorscale:useDelta?'RdBu':'Cividis',reversescale:useDelta,cmin:useDelta?-limit:0,cmax:useDelta?limit:1,opacity:.8}}],layout('PC1','PC2',zr),{responsive:true,displayModeBar:false}); }));
  if (!pcaLinked) { linkCameras(Plotly,'pca-a','pca-b'); pcaLinked=true; }
  pcaDrawn = true; const evr = payload.evr; $('evr').textContent = projection === 'onehot' ? `${(evr.onehotSum2*100).toFixed(1)}% variance · equal eigenvalues, axes arbitrary` : `${(evr.effectSum2*100).toFixed(1)}% variance · effect weighted`;
}
function renderSimulation(message = state.simulation) { if (!message) return; state.simulation = message; $('sim-a').innerHTML = simulationSvg(message.a,message.generation); $('sim-b').innerHTML = simulationSvg(message.b,message.generation); $('sim-status').textContent = `Generation ${message.generation.toLocaleString()}${message.type === 'complete' ? ' · complete' : ''}`; if (message.type === 'complete' || message.type === 'paused' || message.type === 'reset') { state.simRunning = false; $('run').textContent = message.type === 'complete' ? 'Run again' : 'Run'; } }
function renderResult(message) { state.results[message.panel] = message; renderStats(message.panel); if (state.results.A && state.results.B) { renderSpectrum(); if (state.view === 'hypercube' || hyperDrawn) renderHypercube(); if (state.view === 'pca' || pcaDrawn) renderPca(); resetSimulation(); status('Analysis ready. Adjust a concentration to compare environments.'); } }
function request(panel) { status(`Updating environment ${panel}…`); workerClient.request(panel,{concentrations:state.concentrations[panel],maxOrder:state.maxOrder}); }
function workerError(error) { status(`Analysis failed: ${error.message || 'worker error'}`,true); }
function resetSimulation() {
  if (!state.results.A || !state.results.B || !simulationWorker) return;
  const fitnessA = state.results.A.values.slice(); const fitnessB = state.results.B.values.slice(); const codes = decoded.codes.slice();
  simulationWorker.postMessage({type:'reset',revision:Date.now(),fitnessA,fitnessB,codes,populationSize:Number($('population').value),mutationRate:Number($('mutation').value),limit:Number($('limit').value)},[fitnessA.buffer,fitnessB.buffer,codes.buffer]);
}
function applyView(view) { state.view = view; for (const name of ['spectrum','hypercube','pca','simulation']) $(`view-${name}`).hidden = name !== view; if (view === 'hypercube') renderHypercube(); if (view === 'pca') renderPca(); if (view === 'simulation') renderSimulation(); }
function setup() {
  controls = { A:buildSliders($('sliders-a'),'A',state.concentrations.A,(values)=>{state.concentrations.A=values;request('A');}), B:buildSliders($('sliders-b'),'B',state.concentrations.B,(values)=>{state.concentrations.B=values;request('B');}) };
  $('copy').addEventListener('click',()=>{ state.concentrations.A.forEach((value,i)=>controls.B.set(i,value,false)); request('B'); }); wireTabs(document.querySelector('.tabs'),applyView);
  $('order').addEventListener('change',()=>{ state.maxOrder=Number($('order').value); request('A'); request('B'); }); $('hyper-color').addEventListener('change',renderHypercube); $('projection').addEventListener('change',renderPca); $('pca-color').addEventListener('change',renderPca);
  for (const id of ['population','mutation','limit']) $(id).addEventListener('change',resetSimulation);
  $('reset').addEventListener('click',resetSimulation); $('run').addEventListener('click',()=>{ if (state.simRunning) { simulationWorker.postMessage({type:'pause',revision:Date.now()}); state.simRunning=false; $('run').textContent='Run'; } else { if (state.simulation?.type==='complete') resetSimulation(); simulationWorker.postMessage({type:'run',revision:Date.now()}); state.simRunning=true; $('run').textContent='Pause'; } });
}
async function boot() {
  try {
    const response = await fetch('./landscape_data.json'); if (!response.ok) throw new Error(`HTTP ${response.status}`); payload = await response.json(); if (!payload.fullCube || payload.n !== SIZE) throw new Error('The payload is not a complete 15-locus hypercube.');
    decoded = decodePayload(payload); gridIndex = grayGridIndex(decoded.codes); hover = hoverText(); setup();
    const analysisWorker = new Worker(new URL('./workers/analysis.worker.js',import.meta.url),{type:'module'}); workerClient = new LatestWorkerClient(analysisWorker,renderResult,workerError);
    const codes = decoded.codes.slice(); const kaAce = decoded.kaAce.slice(); const antibodies = decoded.antibodies.map((array)=>array.slice()); workerClient.initialize({codes,kaAce,antibodies},[codes.buffer,kaAce.buffer,...antibodies.map((a)=>a.buffer)]);
    simulationWorker = new Worker(new URL('./workers/simulation.worker.js',import.meta.url),{type:'module'}); simulationWorker.addEventListener('message',({data})=>data.type==='error'?workerError(data):renderSimulation(data)); simulationWorker.addEventListener('error',workerError);
    request('A'); request('B');
  } catch (error) { status(`Could not start the explorer: ${error.message}`,true); console.error(error); }
}
boot();
