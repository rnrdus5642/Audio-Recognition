"""Fresh-process GPU and CPU measurements of actual VAD+transform+STT paths."""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import threading
import time

import numpy as np
from common import OUT, ROOT, MODES, RATE, Vad, read, sha, write, memory, transform, stats, old_module
from evaluate import Inputs


def prepare():
    plan = read(OUT/'plan.json')
    predictions = {r['input_key']:r for r in map(json.loads,(OUT/'predictions.jsonl').read_text(encoding='utf-8').splitlines())}
    # Fixed active/inactive strata; do not silently make all measurements silence-heavy.
    pools = {True: [], False: []}
    used = set()
    for stream in plan['streams'].values():
        for frame in stream['frames']:
            key = frame['input_key']
            if key in used:
                continue
            used.add(key)
            pools[bool(predictions[key]['intervals'])].append(key)
    rng = np.random.default_rng(281128)
    selected = []
    for active, count in ((True,64), (False,32)):
        pool = pools[active]
        selected += [{'input_key': pool[i], 'vad_speech': active} for i in rng.choice(len(pool),count,replace=False)]
    rng.shuffle(selected)
    write(OUT/'benchmark-plan.json', {'samples': selected, 'repeats': 2, 'cadence_checks': 20,
        'hop_seconds': .5, 'torch_threads': 2, 'vad_threads': 1,
        'accuracy_plan_sha256': sha(OUT/'plan.json'), 'benchmark_source_sha256': sha(Path(__file__)),
        'sampling': '96 unique 2.5s windows: 64 VAD-speech and 32 VAD-no-speech. Same shuffled set in every mode.',
        'timer': 'VAD + transform + model H2D/forward/D2H + greedy decode, excludes network, microphone and word matching.',
        'process': 'Separate process for every mode and device. FP32 eager, batch1. CUDA sync at timing boundaries.',
        'cpu_percent': 'Process CPU seconds / wall seconds / logical processors *100; cadence includes 0.5s waits.',
        'gpu': 'Tensor memory is process-specific; nvidia-smi utilization, power and dedicated memory cover entire GPU.'})
    print('BENCHMARK_PLAN_READY', flush=True)


class Recognizer:
    def __init__(self, device):
        import torch
        from transformers import HubertConfig, HubertModel
        qa = old_module()
        self.torch, self.device, self.decode = torch, device, qa.decode
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        checkpoint = ROOT/'04_Models_and_Experiments/hubert-base-jamo-extended-20261126/main/selected-model.pt'
        assert sha(checkpoint) == read(OUT/'model-identity.json')['checkpoint_sha256']
        config = HubertConfig.from_dict(read(ROOT/'04_Models_and_Experiments/hubert-base-cost-20261125/hf-base/config.json'))
        config._attn_implementation = 'eager'
        config.apply_spec_augment = False
        config.layerdrop = 0
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            saved = torch.load(checkpoint, weights_only=True, map_location='cpu', mmap=True)
        with torch.device('meta'):
            encoder = HubertModel(config)
            head = torch.nn.Sequential(torch.nn.Dropout(.1), torch.nn.Linear(config.hidden_size,69))
        encoder.load_state_dict(saved['model'],strict=True,assign=True)
        head.load_state_dict(saved['head'],strict=True,assign=True)
        self.encoder = encoder.to(device).eval().requires_grad_(False)
        self.head = head.to(device).eval().requires_grad_(False)
        self.tokens = {v:k for k,v in read(qa.BUNDLE/'vocab.json').items()}

    def sync(self):
        if self.device == 'cuda':
            self.torch.cuda.synchronize()

    def predict(self, waveform):
        torch = self.torch
        with torch.inference_mode():
            values = torch.from_numpy(np.array(waveform, dtype=np.float32, copy=True)[None,:]).to(self.device)
            logits = self.head(self.encoder(values,return_dict=False)[0])
            ids = logits[0].argmax(-1).cpu().tolist()
            return self.decode(ids,self.tokens)[2]


class Monitor:
    def __init__(self):
        self.samples, self.errors = [], []
        args = ['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu',
                '--format=csv,noheader,nounits','--loop-ms=200']
        self.process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        text=True, creationflags=subprocess.CREATE_NO_WINDOW)
        self.start = time.perf_counter()
        self.thread = threading.Thread(target=self._read,daemon=True)
        self.thread.start()

    def _read(self):
        for line in self.process.stdout:
            try:
                gpu, vram, power, temperature = map(float,line.strip().split(','))
                self.samples.append({'seconds':time.perf_counter()-self.start, 'gpu_percent':gpu,
                                     'device_vram_mib':vram, 'power_w':power, 'temperature_c':temperature})
            except Exception as exc:
                self.errors.append(str(exc))

    def stop(self):
        self.process.terminate()
        self.process.wait(timeout=10)
        self.thread.join(timeout=5)
        return {'samples':self.samples, 'errors':self.errors,
                'statistics':{key:stats([r[key] for r in self.samples]) for key in ('gpu_percent','device_vram_mib','power_w')}}


def run(mode, device):
    plan = read(OUT/'plan.json')
    benchmark = read(OUT/'benchmark-plan.json')
    assert benchmark['benchmark_source_sha256'] == sha(Path(__file__))
    data = Inputs(plan)
    samples = [dict(row, wave=np.array(data[row['input_key']],copy=True)) for row in benchmark['samples']]
    predictions = {r['input_key']:r for r in map(json.loads,(OUT/'predictions.jsonl').read_text(encoding='utf-8').splitlines())}
    expected = {row['input_key']:predictions[row['input_key']] for row in samples}
    del predictions, data
    gc.collect()
    process_start = memory()
    model = Recognizer(device)
    before_vad = memory()
    vad_started = time.perf_counter()
    vad = Vad() if mode != 'original' else None
    vad_load_ms = (time.perf_counter()-vad_started)*1000
    after_vad = memory()
    assert model.torch.get_num_threads() == 2
    agreement = {'checks':0, 'exact_token_matches':0}

    def process(row, validate=False):
        model.sync()
        t0, c0 = time.perf_counter(), time.process_time()
        intervals, vad_ms = vad.detect(row['wave']) if vad else ([],0.)
        t1 = time.perf_counter()
        waveform = transform(row['wave'],intervals,mode)
        transform_ms = (time.perf_counter()-t1)*1000
        t2 = time.perf_counter()
        token_ids = model.predict(waveform) if waveform is not None else []
        model.sync()
        t3 = time.perf_counter()
        if validate:
            reference = expected[row['input_key']]
            assert not vad or reference['intervals'] == intervals, row['input_key']
            agreement['checks'] += 1
            agreement['exact_token_matches'] += token_ids == reference['variants'][mode]['prediction']['token_ids']
            if device == 'cuda':
                assert token_ids == reference['variants'][mode]['prediction']['token_ids'], row['input_key']
        return {'total_ms':(t3-t0)*1000, 'vad_ms':vad_ms, 'transform_ms':transform_ms,
                'inference_ms':(t3-t2)*1000, 'cpu_ms':(time.process_time()-c0)*1000,
                'skipped': waveform is None, 'samples': 0 if waveform is None else len(waveform),
                'vad_speech':row['vad_speech']}

    # Warm both full and variable lengths before measuring. No compilation/load time in latency.
    for row in samples[:12]:
        process(row,validate=True)
    if device == 'cuda':
        model.torch.cuda.empty_cache()
        model.torch.cuda.reset_peak_memory_stats()
    steady_before = memory()
    monitor = Monitor()
    t0, c0 = time.perf_counter(), time.process_time()
    rows = []
    for repeat in range(benchmark['repeats']):
        for row in samples:
            rows.append(process(row,validate=repeat==0))
    wall, cpu = time.perf_counter()-t0, time.process_time()-c0
    telemetry = monitor.stop()
    burst = {'wall_seconds':wall, 'cpu_seconds':cpu,
             'cpu_percent_all_logical_cores':cpu/wall/os.cpu_count()*100}
    cadence_rows = []
    monitor = Monitor()
    t0, c0 = time.perf_counter(), time.process_time()
    for index in range(benchmark['cadence_checks']):
        due = t0 + index*benchmark['hop_seconds']
        if due > time.perf_counter():
            time.sleep(due-time.perf_counter())
        cadence_rows.append(process(samples[index]))
    until = t0+benchmark['cadence_checks']*benchmark['hop_seconds']
    if until > time.perf_counter():
        time.sleep(until-time.perf_counter())
    wall, cpu = time.perf_counter()-t0, time.process_time()-c0
    cadence_telemetry = monitor.stop()
    cadence = {'wall_seconds':wall, 'cpu_seconds':cpu,
               'cpu_percent_all_logical_cores':cpu/wall/os.cpu_count()*100,
               'missed_500ms_deadlines':sum(row['total_ms']>500 for row in cadence_rows),
               'latency_ms':stats([r['total_ms'] for r in cadence_rows])}
    gpu_memory = None
    if device == 'cuda':
        gpu_memory = {'peak_allocated_mib':model.torch.cuda.max_memory_allocated()/2**20,
                      'peak_reserved_mib':model.torch.cuda.max_memory_reserved()/2**20,
                      'allocated_mib':model.torch.cuda.memory_allocated()/2**20,
                      'reserved_mib':model.torch.cuda.memory_reserved()/2**20}
    result = {'device':device, 'mode':mode, 'logical_cpus':os.cpu_count(), 'agreement':agreement,
              'process_memory_mib':{'before_model':process_start,'before_vad':before_vad,'after_vad':after_vad,
                                    'steady_before':steady_before,'final':memory()},
              'vad_load_ms':vad_load_ms, 'gpu_tensor_memory_mib':gpu_memory, 'burst':burst, 'cadence_2hz':cadence,
              'timing':{key:stats([r[key] for r in rows]) for key in ('total_ms','vad_ms','transform_ms','inference_ms','cpu_ms')},
              'active_timing':{key:stats([r[key] for r in rows if r['vad_speech']]) for key in ('total_ms','vad_ms','inference_ms')},
              'inactive_timing':{key:stats([r[key] for r in rows if not r['vad_speech']]) for key in ('total_ms','vad_ms','inference_ms')},
              'checks':len(rows), 'skipped':sum(r['skipped'] for r in rows),
              'mean_input_seconds':float(np.mean([r['samples']/RATE for r in rows])),
              'raw_timings':rows, 'burst_device_telemetry':telemetry, 'cadence_device_telemetry':cadence_telemetry}
    write(OUT/'benchmark'/f'{device}-{mode}.json',result)
    print(json.dumps({'device':device,'mode':mode,'total_ms':result['timing']['total_ms'],
                      'cpu_2hz':cadence['cpu_percent_all_logical_cores'], 'memory':gpu_memory,
                      'rss_mib':result['process_memory_mib']['final']['rss_mib'],'agreement':agreement}),flush=True)


def all_jobs():
    prepare()
    jobs = [('cuda','original'),('cuda','concat'),('cuda','mute'),
            ('cpu','mute'),('cpu','original'),('cpu','concat')]
    for device, mode in jobs:
        print('MEASURING '+device+' '+mode,flush=True)
        result = subprocess.run([sys.executable,'-B','-X','utf8',str(Path(__file__)),mode,'--device',device],
                                creationflags=subprocess.CREATE_NO_WINDOW)
        if result.returncode:
            raise RuntimeError(f'Benchmark failed: {device} {mode}')
    write(OUT/'benchmark/complete.json',{'jobs':jobs})
    print('ALL_BENCHMARKS_COMPLETE',flush=True)


if __name__ == '__main__':
    import sys
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['prepare','all',*MODES])
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    args = parser.parse_args()
    if args.mode == 'all':
        all_jobs()
    elif args.mode == 'prepare':
        prepare()
    else:
        run(args.mode,args.device)
