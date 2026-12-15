export class LatestWorkerClient {
  constructor(worker, onResult, onError = () => {}) {
    this.worker = worker; this.onResult = onResult; this.onError = onError;
    this.active = null; this.pending = new Map(); this.latestRevision = new Map(); this.revision = 0;
    worker.addEventListener('message', ({ data }) => this.receive(data));
    worker.addEventListener('error', onError);
  }
  initialize(message, transfer = []) { this.worker.postMessage({ ...message, type: 'initialize', revision: ++this.revision }, transfer); }
  request(panel, payload) {
    const request = { ...payload, type: 'update-environment', panel, revision: ++this.revision };
    this.latestRevision.set(panel, request.revision);
    if (this.active) this.pending.set(panel, request); else this.start(request);
    return request.revision;
  }
  start(request) { this.active = request; this.worker.postMessage(request); }
  receive(message) {
    if (message.type === 'error') { this.onError(message); this.finish(); return; }
    if (message.type !== 'analysis-result') return;
    if (message.revision === this.latestRevision.get(message.panel)) this.onResult(message);
    this.finish();
  }
  finish() {
    this.active = null;
    if (!this.pending.size) return;
    const next = [...this.pending.values()].sort((a, b) => b.revision - a.revision)[0];
    this.pending.delete(next.panel); this.start(next);
  }
}
