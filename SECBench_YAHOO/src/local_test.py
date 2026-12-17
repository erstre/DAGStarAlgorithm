"""Transport and semantics test; no link shaping or device quotas in this mode."""
from pathlib import Path
import argparse, json, os, shutil, subprocess, sys, time
from contextlib import ExitStack
from metrics import summarize

def wait_text(path, phrase, procs, timeout=60):
    start=time.monotonic()
    while time.monotonic()-start<timeout:
        if path.exists() and phrase in path.read_text():return
        if any(p.poll() is not None for p in procs): raise RuntimeError(f'Exited while waiting for {phrase}')
        time.sleep(.05)
    raise RuntimeError(f'Timeout waiting for {phrase} in {path}')

def configs(folder, gen_host, track_host, data, rate, seconds):
    (folder/'datagen.yaml').write_text(f"""data_rate: {rate}
period: 1000
chunk_size: 1
pattern: [{{type: uniform}}]
data_source:
  type: csv
  file: {data}
duration: {seconds}
host: {gen_host}
ports: [8082]
mqtt: {{enabled: false}}
kafka: {{enabled: false}}
""")
    (folder/'tracker.yaml').write_text(f"""connection:
  type: tcp
  mode: server
  host: {track_host}
  port: 9000
  backlog: 64
  read_buffer_bytes: 65536
processing:
  sample: 100
  latency_worker_threads: 1
  spool_file: spool.csv
  latency_output_file: latency.csv
  print_to_terminal: false
  print_only_latency: false
  print_consumed_tuples: false
""")
def local_test(args):
    base=Path(args.root).resolve()
    folder=Path(args.output).resolve()
    folder.mkdir(parents=True,exist_ok=False)
    plan=next(p for p in json.loads((base/'plans.json').read_text())['plans'] if p['plan_id']==args.plan)
    devs=sorted({d['device'] for d in plan['placement'].values()})
    ips={d:f'127.21.0.{i+1}' for i,d in enumerate(devs)}
    props={op:ips[v['device']] for op,v in plan['placement'].items()}
    props.update(generator='127.21.0.51',tracker='127.21.0.52')
    (folder/'plan.properties').write_text(''.join(f'{k}={v}\n' for k,v in props.items()))
    warm,measured=2,5
    configs(folder,props['generator'],props['tracker'],Path(args.data).resolve(),1000,warm+measured+2)
    with ExitStack() as stack:
        procs=[]
        def start(name, argv):
            f=stack.enter_context((folder/(name+'.log')).open('w'))
            p=subprocess.Popen(argv,cwd=folder,stdout=f,stderr=subprocess.STDOUT)
            procs.append(p)
            def stop():
                if p.poll() is None:
                    p.terminate()
                    try:p.wait(4)
                    except subprocess.TimeoutExpired:p.kill();p.wait()
            stack.callback(stop)
            return p
        tracker=start('tracker',[str(Path(args.tracker).resolve()),'tracker.yaml'])
        for d,ip in ips.items():
            start('worker-'+ip,['java','-Xms8m','-Xmx64m','-XX:+UseSerialGC','-XX:ActiveProcessorCount=1','-cp',str(base/'build'),'YahooWorker','plan.properties',ip])
        for ip in ips.values():wait_text(folder/f'worker-{ip}.log','WORKER_READY',procs)
        wait_text(folder/('worker-'+props['join']+'.log'),'LOOKUP_READY',procs)
        gen=start('generator',[str(base/'build/datagen'),'datagen.yaml']);gen.wait(warm+measured+30)
        if gen.returncode:raise RuntimeError('SECBench datagen failed')
        wait_text(folder/('worker-'+props['source']+'.log'),'SOURCE_EOF',[p for p in procs if p!=gen])
        time.sleep(.35)
    result=summarize(folder,1000,warm,measured)
    window=json.loads((folder/'window.json').read_text())
    with open(args.data) as f:
        next(f)
        import itertools
        views=sum(line.split(',')[4]=='view' for line in itertools.islice(f,window['input_events']))
    if views!=window['all_tracker_updates']: raise ValueError(f'Input/output mismatch {views} vs {window["all_tracker_updates"]}')
    result.update(plan=args.plan,mode='unshaped_loopback_functional_test',all_input_events=window['input_events'],expected_views=views,all_tracker_updates=window['all_tracker_updates'])
    (folder/'test.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['root','output','plan','tracker','data']:p.add_argument('--'+name,required=True)
    local_test(p.parse_args())
