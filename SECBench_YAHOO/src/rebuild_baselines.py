"""Extract the three optimizer placements from the pinned public APEROL checkout.
Run this script beside plans.json from the original kit (see --help)."""
import argparse, json, re, subprocess, tempfile
from pathlib import Path

PIN = '9454ef5aedb25e5113854f13f742a729945491f8'
PRINT = '''
        for (Vertex vertex : bestPlan.getVertices()) {
            System.out.printf("PLAN %s %s %s%n", idToOperatorMapping.get(vertex.getOperatorId()),
                    siteMapping.get(vertex.getSite()).getSiteName(),
                    platformMapping.get(vertex.getPlatform()).getPlatformName());
        }'''

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkout',type=Path);p.add_argument('original_kit',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();repo=a.checkout.resolve();kit=a.original_kit.resolve();out=a.output.resolve()
    pin=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
    if pin!=PIN:raise SystemExit(f'Expected APEROL {PIN}')
    out.mkdir(exist_ok=True,parents=True)
    plans=json.loads((kit/'plans.json').read_text())
    if len(plans['plans'])!=25:raise ValueError('Expected the 25 original kit plans')
    sources=[s for module in ('core','optimizer') for s in (repo/module/'src/main/java').rglob('*.java')]
    flow=next(s for s in sources if s.name=='FlowOptimizer.java');sources.remove(flow)
    with tempfile.TemporaryDirectory() as td:
        temp=Path(td);classes=temp/'classes';classes.mkdir()
        patched=temp/'FlowOptimizer.java'
        marker='    private void printBestPlanCost(Graph bestPlan) {'
        original=flow.read_text()
        assert original.count(marker)==1
        patched.write_text(original.replace(marker,marker+PRINT).replace('//                printBestPlanCost(bestPlan);','                printBestPlanCost(bestPlan);'))
        jar=repo/'aperol.jar'
        subprocess.run(['java','-m','jdk.compiler/com.sun.tools.javac.Main','-proc:none','-encoding','UTF-8','-cp',str(jar),'-d',str(classes),*map(str,sources),str(patched)],check=True)
        for i,alg in enumerate(['governor','spring-relax','e-gsp'],1):
            files=repo/'networks/fitiot/15'
            cmd=['java','-cp',f'{classes}:{jar}','optimizer.StandaloneRunner','-ccm','latency','-cp',str(repo/'costs/latency/fitiot-data/fitiot-yahoo-cost-file.json'),'-nn','15','-wfn','yahoo-benchmark','-iwp',str(repo/'workflows/yahoo-benchmark-ifogsim.json'),'-wp',str(repo/'workflows/yahoo-benchmark_optimizer.json'),'-np',str(files/'network_15_1_fitiot.json'),'-lp',str(files/'network_15_1_pair_lat.txt'),'-pl',str(files/'network_15_1_links.txt'),'-a',alg,'-bs','1000','-ni','1','-nh','6','-pc','3000','-t','600000','-p','1']
            with (out/f'{alg}.log').open('w') as log:subprocess.run(cmd,cwd=repo,stdout=log,stderr=subprocess.STDOUT,check=True)
            rows=[line.split()[1:] for line in (out/f'{alg}.log').read_text().splitlines() if line.startswith('PLAN ')]
            placement={op:{'device':dev+'.cloud' if dev=='rpi3-5.grenoble' else dev,'framework':framework} for op,dev,framework in rows}
            assert len(rows)==7 and set(placement)==set(plans['plans'][0]['placement'])
            plans['plans'].append({'plan_id':f'B{i}','group':alg,'placement':placement})
    output=out/'plans.json';output.write_text(json.dumps(plans,indent=1))
    subprocess.run(['python3',str(kit/'estimate_cost.py'),str(output)],check=True)
if __name__=='__main__':main()
