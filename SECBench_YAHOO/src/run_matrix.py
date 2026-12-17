"""SECBench runner for the kit's YAHOO graph. Run on a Linux Docker/Containernet host."""
import argparse
import csv
from dataclasses import replace
import gzip
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
from uuid import uuid4
from local_test import configs
from metrics import summarize

FIELDS = 'plan_id rate repetition median_latency_ms p95_latency_ms mean_latency_ms tuples_at_tracker expected_tuples saturated notes'.split()
IMAGE = 'yahoo-secbench:local'

def compile_plan(placement, topo, dataset, folder):
    from nebulastream_environment import make_plan
    aliases = {n['id']: f'n{i:02}' for i,n in enumerate(topo['nodes'],1)}
    config = {
        'hardware': [dict(id=aliases[n['id']],cpu=n['cpu'],memory=n['memory']) for n in topo['nodes']],
        'network': {'topology':'custom','subnet':'10.177.0.0/24','link_subnet':'10.178.0.0/20',
            'links':[{'link':aliases[e['a']]+':'+aliases[e['b']],'latency':e['latency_ms'],'bandwidth':100} for e in topo['links']],
            'cli_node':aliases[placement['sink']['device']],'cli_link':{'latency':0,'bandwidth':1000}},
        'deployment':{'worker_image':IMAGE,'cli_image':IMAGE,'publish_ports':False,'cli_cpu':1,'cli_memory':'1g'}}
    p=make_plan(config,folder,{'gen':{'image':IMAGE,'cpu':1,'memory':'1g','attach_to':aliases[placement['source']['device']],'link':{'latency':0,'bandwidth':1000}}})
    names={short:long for long,short in aliases.items()};names.update(gen='datagen',nebuli='rtracker')
    mounts={names[h.id]:[f'{folder}:/run/ysb:rw'] for h in p.all_hosts}
    mounts['datagen'].append(f'{dataset}:/work/data.csv:ro')
    p = replace(p, workers=[replace(h,id=names[h.id]) for h in p.workers],
        services=[replace(h,id=names[h.id]) for h in p.services],
        cli=replace(p.cli,id=names[p.cli.id]),
        service_settings={names[k]:dict(v,attach_to=names[v['attach_to']]) for k,v in p.service_settings.items()},
        links=[replace(e,left=names[e.left],right=names[e.right]) for e in p.links],
        routes=[dict(r,host=names[r['host']]) for r in p.routes],mounts=mounts)
    return p

def stop_child(p):
    if p is not None and p.poll() is None:
        p.terminate()
        try:p.wait(12)
        except subprocess.TimeoutExpired:p.kill();p.wait()

def wait_logs(paths, keyword, timeout=240):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        if all(p.is_file() and keyword in p.read_text(errors='replace') for p in paths):return
        failed=[p for p in paths if p.exists() and 'FAILED ' in p.read_text(errors='replace')]
        if failed:raise RuntimeError(f'Worker failed: {failed}')
        time.sleep(.25)
    missing=[p.name for p in paths if not p.exists() or keyword not in p.read_text(errors='replace')]
    raise RuntimeError(f'Timed out waiting for {keyword} in {missing}')

def run_one(args, case, row, folder, topology):
    import docker
    import deploy_nebulastream as deploy
    from mininet.net import Containernet
    from mininet.link import TCLink, TCIntf
    from mininet.node import Docker
    from mininet.log import setLogLevel
    class RoutedDocker(Docker):
        def IP(self, intf=None):
            return self.params['service_ip'] if intf is None else super().IP(intf)
    class ShapedInterface(TCIntf):
        bwParamMax = 1_000_000
        def config(self, **kwargs):
            result=super().config(**kwargs)
            for item in result.get('tcoutputs',[]):
                if item.strip() and 'No such file or directory' not in item and 'Warning:' not in item:
                    raise RuntimeError(f'tc failed on {self.name}: {item}')
            return result
    setLogLevel('warning')
    folder.mkdir(parents=True,exist_ok=False)
    placement=case['placement'];p=compile_plan(placement,topology,args.data,folder)
    ips={h.id:h.ip for h in p.all_hosts}
    props={op:ips[v['device']] for op,v in placement.items()}
    props.update(generator=ips['datagen'],tracker=ips['rtracker'])
    (folder/'plan.properties').write_text(''.join(f'{k}={v}\n' for k,v in props.items()))
    rate=int(row['rate'])
    configs(folder,ips['datagen'],ips['rtracker'],'/work/data.csv',rate,args.warm+args.measured+5)
    (folder/'deployment.json').write_text(json.dumps(p.as_dict(),indent=2)+'\n')
    client=docker.from_env(timeout=90);net=None;made=[];run_id=uuid4().hex
    monitor=None;rf=None;ef=None
    def launch(host, cmd, log):
        c=client.containers.get('mn.'+host)
        shell=f'cd /run/ysb && exec {cmd} > {log} 2>&1'
        record=client.api.exec_create(c.id,['bash','-c',shell],stdin=False)
        client.api.exec_start(record['Id'],detach=True)
        return record['Id']
    try:
        deploy.preflight(p)
        print('Creating 15 devices, generator and tracker',flush=True)
        net=Containernet(controller=None,ipBase=p.subnet)
        deploy.build_network(p,net,TCLink,ShapedInterface,made,RoutedDocker,run_id)
        print('Links created',flush=True)
        net.start()
        print('Installing tree routes',flush=True)
        deploy.configure_hosts(p)
        print('Verifying link shaping, routes and quotas',flush=True)
        evidence={}
        for h in p.all_hosts:
            c=client.containers.get('mn.'+h.id);limits=c.attrs['HostConfig']
            if limits['NanoCpus']!=round(h.cpu*1e9) or limits['Memory']!=int(h.memory[:-1])*({'g':2**30,'m':2**20}[h.memory[-1]]):
                raise RuntimeError(f'Unexpected resource limits on {h.id}')
            rc,qdisc=c.exec_run(['tc','qdisc','show'])
            rc2,routes=c.exec_run(['ip','-j','route','show'])
            if rc or rc2:raise RuntimeError('Cannot verify shaping and routing')
            qdisc=qdisc.decode();routes=json.loads(routes)
            if not all(any(rt.get('dst','').removesuffix('/32')==a.ip for rt in routes) for a in p.all_hosts if a.id!=h.id):
                raise RuntimeError(f'Missing service routing entry on {h.id}')
            for e in p.links:
                if h.id not in (e.left,e.right):continue
                intf=e.left_interface if h.id==e.left else e.right_interface
                lines=[ln for ln in qdisc.splitlines() if f' dev {intf} ' in ln]
                if not any('htb ' in ln or 'tbf ' in ln for ln in lines) or (e.latency and not any('netem ' in ln for ln in lines)):
                    raise RuntimeError(f'Required shaping missing on {h.id}:{intf}')
            evidence[h.id]=dict(ip=h.ip,NanoCpus=limits['NanoCpus'],memory=limits['Memory'],qdisc=qdisc,routes=routes)
        (folder/'runtime_network.json').write_text(json.dumps(evidence,indent=1)+'\n')
        print('Starting tracker and JVMs',flush=True)
        launch('rtracker','/usr/local/bin/rtracker tracker.yaml','tracker.log')
        wait_logs([folder/'tracker.log'],'Listening on')
        jobs=[]
        for h in p.workers:
            cmd=f'java -Xms8m -Xmx64m -XX:+UseSerialGC -XX:ActiveProcessorCount=1 -cp /usr/local/share/yahoo YahooWorker plan.properties {h.ip}'
            jobs.append(launch(h.id,cmd,'worker-'+h.id+'.log'))
        wait_logs([folder/('worker-'+h.id+'.log') for h in p.workers],'WORKER_READY')
        wait_logs([folder/('worker-'+placement['join']['device']+'.log')],'LOOKUP_READY')
        print('All JVMs and the lookup table are ready',flush=True)
        rf=(folder/'resources.jsonl').open('w');ef=(folder/'resource-errors.log').open('w')
        monitor=subprocess.Popen([sys.executable,'-u',str(args.resource_tracker),'--json','-i','5'],stdout=rf,stderr=ef)
        print('Starting events at',rate,'events/s',flush=True)
        generator=launch('datagen','/usr/local/bin/datagen datagen.yaml','generator.log')
        deadline=time.monotonic()+args.warm+args.measured+180
        while client.api.exec_inspect(generator)['Running']:
            if monitor.poll() is not None:raise RuntimeError('Resource tracker stopped')
            if time.monotonic()>deadline:raise RuntimeError('Data generator timed out')
            time.sleep(1)
        if client.api.exec_inspect(generator)['ExitCode']!=0:raise RuntimeError('Data generator failed')
        wait_logs([folder/('worker-'+placement['source']['device']+'.log')],'SOURCE_EOF')
        if any(not client.api.exec_inspect(job)['Running'] for job in jobs):raise RuntimeError('A JVM exited')
        time.sleep(2)
        stop_child(monitor);monitor=None;rf.flush()
        resources={json.loads(line)['name'] for line in (folder/'resources.jsonl').read_text().splitlines() if line.strip()}
        if not {'mn.'+h.id for h in p.all_hosts} <= resources:raise RuntimeError('Incomplete per-container resource data')
        result=summarize(folder,rate,args.warm,args.measured)
        if not result['tuples_at_tracker']:raise RuntimeError('Zero measured tracker updates')
        return result
    finally:
        stop_child(monitor)
        if rf:rf.close()
        if ef:ef.close()
        try:
            if net is not None:net.stop()
        finally:
            for h in made:deploy.remove_owned_container(h,run_id)
            client.close()

def parse_args():
    p=argparse.ArgumentParser()
    for arg in ('root','data','out','secbench','resource-tracker'):p.add_argument('--'+arg,required=True,type=Path)
    p.add_argument('--warm',type=int,default=30);p.add_argument('--measured',type=int,default=120)
    p.add_argument('--pilot',help='Run one untimed configuration check outside the matrix (plan ID).')
    p.add_argument('--copy-evidence',type=Path)
    return p.parse_args()

def archive(folder,out):
    import tarfile
    out.mkdir(parents=True,exist_ok=True)
    target=out/(folder.name+'.tar.gz');tmp=target.with_suffix('.tmp')
    with tarfile.open(tmp,'w:gz',compresslevel=1) as f:f.add(folder,arcname=folder.name)
    tmp.replace(target)

def main():
    a=parse_args()
    for key in ('root','data','out','secbench','resource_tracker'):
        setattr(a,key,getattr(a,key).resolve())
    sys.path.insert(0,str(a.secbench))
    data=json.loads((a.root/'plans.json').read_text())['plans']
    cases={p['plan_id']:p for p in data};topology=json.loads((a.root/'topology_fitiot15.json').read_text())
    with (a.root/'schedule.csv').open() as f: schedule=list(csv.DictReader(f))
    if a.pilot:schedule=[dict(sequence='0',plan_id=a.pilot,rate=schedule[0]['rate'],repetition='0')]
    a.out.mkdir(parents=True,exist_ok=True);record=a.out/'measurements.csv'
    previous=[]
    if record.exists():
        with record.open() as f:previous=list(csv.DictReader(f))
    for row in schedule:
        key=row['plan_id'];rep=row['repetition'];rate=row['rate']
        done=[r for r in previous if (r['plan_id'],r['rate'],r['repetition'])==(key,rate,rep)]
        if any(r['notes'].startswith('ok') for r in done) or len(done)>=2:continue
        for attempt in range(len(done)+1,3):
            folder=a.out/f"{int(row['sequence']):03}_{key}_r{rep}_a{attempt}"
            print('Run',folder.name,flush=True)
            data_row=dict(plan_id=key,repetition=rep,rate=rate,expected_tuples=int(rate)*a.measured/3)
            ok=False
            try:
                data_row.update(run_one(a,cases[key],row,folder,topology));ok=True
                data_row['notes']='ok'+(' after retry' if attempt==2 else '')
            except Exception as e:
                folder.mkdir(parents=True,exist_ok=True)
                (folder/'error.txt').write_text(traceback.format_exc())
                data_row['notes']=f'failed attempt {attempt}: {e}'
            if a.copy_evidence:archive(folder,a.copy_evidence)
            with record.open('a',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=FIELDS)
                if f.tell()==0:writer.writeheader()
                writer.writerow(data_row);f.flush();os.fsync(f.fileno())
            if a.copy_evidence:shutil.copy2(record,a.copy_evidence/record.name)
            print(json.dumps(data_row),flush=True)
            if ok:break
            if a.pilot:return 1
    return 0
if __name__=='__main__':sys.exit(main())
