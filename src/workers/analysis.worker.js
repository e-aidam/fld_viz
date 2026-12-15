import { analyze, fitness, lowPass, makeCodeToRow, orderTable, populationStats } from '../numerics.js';

let data;
self.onmessage = ({ data: message }) => {
  try {
    if (message.type === 'initialize') {
      data = { codes: message.codes, kaAce: message.kaAce, antibodies: message.antibodies };
      data.codeToRow = makeCodeToRow(data.codes); data.orders = orderTable(data.codes.length);
      self.postMessage({ type: 'initialized', revision: message.revision }); return;
    }
    if (message.type !== 'update-environment' || !data) return;
    const values = fitness(data.kaAce, data.antibodies, message.concentrations);
    const spectrum = analyze(values, data.codes, data.orders);
    const stats = populationStats(values, data.codes, data.codeToRow);
    const filtered = message.maxOrder < 15 ? lowPass(values, data.codes, message.maxOrder, data.orders) : null;
    const transfer = [values.buffer]; if (filtered) transfer.push(filtered.buffer);
    self.postMessage({ type: 'analysis-result', revision: message.revision, panel: message.panel, concentrations: message.concentrations, values, filtered, spectrum, stats }, transfer);
  } catch (error) {
    self.postMessage({ type: 'error', revision: message.revision, message: error.message });
  }
};
