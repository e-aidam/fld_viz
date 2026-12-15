import { AB_SHORT, C_HI, C_LO } from './constants.js';

export function positionToConcentration(position) {
  return position === 0 ? 0 : 10 ** (C_LO + (position - 1) * (C_HI - C_LO) / 199);
}
export function concentrationToPosition(value) {
  if (!(value > 0)) return 0;
  return Math.max(1, Math.min(200, Math.round(1 + (Math.log10(value) - C_LO) * 199 / (C_HI - C_LO))));
}
export function formatConcentration(value) {
  if (!(value > 0)) return 'none';
  const units = [[1e-12, 'pM'], [1e-9, 'nM'], [1e-6, 'µM'], [1e-3, 'mM']];
  for (let i = units.length - 1; i >= 0; i -= 1) if (value >= units[i][0] || i === 0) {
    const scaled = value / units[i][0]; return `${scaled >= 100 ? scaled.toFixed(0) : scaled >= 10 ? scaled.toFixed(1) : scaled.toPrecision(2)} ${units[i][1]}`;
  }
  return `${value.toExponential(1)} M`;
}
export function buildSliders(container, panel, values, onChange) {
  container.replaceChildren();
  const header = document.createElement('div'); header.className = 'rail-head';
  header.innerHTML = `<span>Antibody concentration</span><button type="button" class="quiet">Clear all</button>`; container.append(header);
  const update = (index, value, notify = true) => {
    values[index] = value; const input = container.querySelector(`#c-${panel}-${index}`); input.value = concentrationToPosition(value);
    container.querySelector(`#out-${panel}-${index}`).textContent = formatConcentration(value); if (notify) onChange(values.slice());
  };
  header.querySelector('button').addEventListener('click', () => { AB_SHORT.forEach((_, i) => update(i, 0, false)); onChange(values.slice()); });
  AB_SHORT.forEach((name, index) => {
    const row = document.createElement('div'); row.className = 'slider-row';
    row.innerHTML = `<label for="c-${panel}-${index}"><span>${name}</span><output id="out-${panel}-${index}" for="c-${panel}-${index}">${formatConcentration(values[index])}</output></label><input id="c-${panel}-${index}" type="range" min="0" max="200" step="1" value="${concentrationToPosition(values[index])}" aria-label="${name} concentration in environment ${panel}">`;
    row.querySelector('input').addEventListener('input', (event) => update(index, positionToConcentration(Number(event.target.value)))); container.append(row);
  });
  return { set: update };
}

export function wireTabs(container, onChange) {
  const tabs = [...container.querySelectorAll('[role="tab"]')];
  const select = (tab) => { tabs.forEach((item) => { const active = item === tab; item.setAttribute('aria-selected', active); item.tabIndex = active ? 0 : -1; }); onChange(tab.dataset.view); };
  container.addEventListener('click', (event) => { const tab = event.target.closest('[role="tab"]'); if (tab) select(tab); });
  container.addEventListener('keydown', (event) => { const current = tabs.indexOf(document.activeElement); if (current < 0 || !['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return; event.preventDefault(); const next = event.key === 'Home' ? 0 : event.key === 'End' ? tabs.length - 1 : (current + (event.key === 'ArrowRight' ? 1 : -1) + tabs.length) % tabs.length; tabs[next].focus(); select(tabs[next]); });
}
