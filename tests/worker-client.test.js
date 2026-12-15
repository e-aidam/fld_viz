import { describe, expect, it, vi } from 'vitest';
import { LatestWorkerClient } from '../src/worker-client.js';
class FakeWorker { constructor(){this.listeners={};this.sent=[];} addEventListener(type,fn){this.listeners[type]=fn;} postMessage(message,transfer=[]){this.sent.push({message,transfer});} emit(data){this.listeners.message({data});} }
describe('LatestWorkerClient',()=>{
  it('keeps one active request and only the latest pending panel state',()=>{const worker=new FakeWorker();const results=[];const client=new LatestWorkerClient(worker,(x)=>results.push(x));client.request('A',{concentrations:[1]});client.request('A',{concentrations:[2]});client.request('A',{concentrations:[3]});expect(worker.sent).toHaveLength(1);worker.emit({type:'analysis-result',panel:'A',revision:1});expect(results).toHaveLength(0);expect(worker.sent[1].message.concentrations).toEqual([3]);worker.emit({type:'analysis-result',panel:'A',revision:3});expect(results).toHaveLength(1);});
  it('propagates worker errors',()=>{const worker=new FakeWorker();const error=vi.fn();const client=new LatestWorkerClient(worker,()=>{},error);client.request('A',{});worker.emit({type:'error',message:'bad'});expect(error).toHaveBeenCalled();});
  it('passes transfer lists when initialized',()=>{const worker=new FakeWorker();const client=new LatestWorkerClient(worker,()=>{});const buffer=new ArrayBuffer(4);client.initialize({codes:new Uint16Array(buffer)},[buffer]);expect(worker.sent[0].transfer).toEqual([buffer]);});
});
