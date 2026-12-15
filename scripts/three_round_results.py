"""Validation and aggregation for run_three_rounds.sh; no model API calls."""
import argparse
import csv
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from eval.agents.terminus2 import terminus_options


def load_json(path):
    return json.loads(path.read_text())


def write_json(path,data):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    temporary.replace(path)


def records(path,expected):
    data = load_json(path)
    if not isinstance(data,list) or len(data)!=len(expected) or {r['id'] for r in data}!=set(expected):
        raise ValueError(f'Incomplete, duplicate or unknown IDs: {path}')
    return data


def predictions(path,expected):
    data = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(data)!=len(expected) or {r['id'] for r in data}!=set(expected):
        raise ValueError(f'Missing, duplicate or unknown predictions: {path}; resume this campaign')
    if any(not isinstance(r.get('response'),str) or not r['response'].strip() for r in data):
        raise ValueError(f'Empty/invalid prediction: {path}')
    return {r['id']:r['response'] for r in data}


def checked_score(directory,expected):
    predicted = predictions(directory/'predictions.jsonl',expected)
    judged = records(directory/'judgments.json',expected)
    for item in judged:
        score = item.get('score')
        verdict = item.get('judged_response') or ''
        if (not isinstance(score,(int,float)) or isinstance(score,bool) or not math.isfinite(score)
            or not 0<=score<=1 or not isinstance(item.get('correct'),bool)
            or verdict=='invalid' or verdict.startswith(('Evaluation error:','Error during evaluation:'))):
            raise ValueError(f"Invalid or failed judgment: {item['id']} in {directory}")
        if item.get('response')!=predicted[item['id']]:
            raise ValueError(f"Judgment is for a different prediction: {item['id']}")
    metrics = load_json(directory/'metrics.json')
    if any(metrics.get(key)!=value for key,value in {
        'num_predictions':len(expected),'num_matched':len(expected),'num_missing':0}.items()):
        raise ValueError(f'Incomplete score counts: {directory}')
    score = sum(r['score'] for r in judged)/len(judged)
    accuracy = sum(r['correct'] for r in judged)/len(judged)*100
    overall = metrics['overall']
    if (overall['Average Score']!=round(score,4) or overall['Accuracy (%)']!=round(accuracy,2)
        or overall['Details']['total']!=len(expected)):
        raise ValueError(f'Metrics disagree with per-question judgments: {directory}')
    return judged,overall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('plan','prepare','check-predictions','check-score','summarize'))
    parser.add_argument('--results-dir',type=Path,required=True)
    parser.add_argument('--benchmark',type=Path,required=True)
    parser.add_argument('--round',type=int,choices=(1,2,3))
    parser.add_argument('--terminus-no-recording',action='store_true')
    args = parser.parse_args()
    benchmark = load_json(args.benchmark)
    expected = {r['id']:r for r in benchmark}
    if len(benchmark)!=15 or len(expected)!=15:
        raise ValueError('Expected exactly 15 unique benchmark records')
    output = args.results_dir.resolve()
    if args.action in ('plan','prepare'):
        options = terminus_options()
        options['record_terminal_session'] = not args.terminus_no_recording
        sources = ['run_three_rounds.sh','scripts/three_round_results.py','eval/predict.py','eval/score.py',
            'eval/agents/terminus2.py','eval/agents/local_terminal.py','eval/judge.py','eval/config.py',
            'eval/metrics.py','eval/_openai_client.py','eval/_extract.py','eval/judge_templates.yaml','config/parity-prompt.txt']
        digest = hashlib.sha256(args.benchmark.read_bytes())
        for name in sources:
            digest.update(name.encode()+b'\0'+(ROOT/name).read_bytes())
        for record in benchmark:
            for name in record.get('files',[]):
                if name.startswith(('http://','https://')):
                    continue
                path = (ROOT/'PhySciBench/files'/name).resolve()
                if not path.is_relative_to((ROOT/'PhySciBench/files').resolve()):
                    raise ValueError('Unsafe attachment path')
                digest.update(name.encode()+b'\0'+path.read_bytes())
        manifest = {'agent':'terminus-2','environment':'local','predict_model':'deepseek-v4.1-flash',
            'judge_model':'gpt-5.5','base_url':os.environ['OPENAI_BASE_URL'],'rounds':3,'tasks_per_round':15,
            'timeout_sec':1800,'concurrency':1,'harbor_version':version('harbor'),'options':options,
            'source_fingerprint':digest.hexdigest(),'task_ids':sorted(expected)}
        if args.action=='plan':
            print(json.dumps(manifest,ensure_ascii=False,indent=2))
            print(f'Results: {output}\nOrder: predict 1 -> predict 2 -> predict 3 -> score 1 -> score 2 -> score 3 -> summarize')
            return
        from eval.agents.local_terminal import LocalTerminalEnvironment
        if os.geteuid()==0:
            raise ValueError('Run local Terminus-2 without sudo')
        LocalTerminalEnvironment.check_dependencies(options['record_terminal_session'])
        output.mkdir(parents=True,exist_ok=True)
        path = output/'manifest.json'
        if path.exists() and load_json(path)!=manifest:
            raise ValueError('Campaign inputs/settings changed; choose a new --results-dir')
        write_json(path,manifest)
        print(f'Campaign: {output}; 3 x 15 predictions, then independent judging of all 3 rounds')
        return
    if args.action=='check-predictions':
        predictions(output/f'run-{args.round}/predictions.jsonl',expected)
        print(f'Round {args.round}: all 15 predictions complete')
        return
    if args.action=='check-score':
        checked_score(output/f'run-{args.round}',expected)
        print(f'Round {args.round}: all 15 judgments valid')
        return
    manifest = load_json(output/'manifest.json')
    runs,rows = [],[]
    for number in range(1,4):
        judged,overall = checked_score(output/f'run-{number}',expected)
        runs.append({'round':number,'tasks':15,'average_score':overall['Average Score'],
                     'accuracy_percent':overall['Accuracy (%)']})
        for result in judged:
            rows.append({'round':number,'id':result['id'],'type':expected[result['id']].get('type'),
                         'score':result['score'],'correct':result['correct']})
    summary = {**manifest,'completed_rounds':3,'runs':runs,
        'across_rounds':{key:{'mean':statistics.mean(r[key] for r in runs),
            'sample_sem':statistics.stdev(r[key] for r in runs)/math.sqrt(3)}
            for key in ('average_score','accuracy_percent')}}
    write_json(output/'summary.json',summary)
    for filename,data in (('per_round.csv',runs),('per_task.csv',rows)):
        with (output/filename).open('w',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    print(json.dumps(summary['across_rounds'],indent=2))


if __name__=='__main__':
    try:
        main()
    except PackageNotFoundError:
        print('ERROR: Harbor dependency missing. Activate harbor-physcibench-adaptor or set PYTHON_BIN to its Python.',file=sys.stderr)
        raise SystemExit(1)
    except (ValueError,KeyError,OSError,json.JSONDecodeError) as exc:
        message = str(exc)
        if os.environ.get('OPENAI_API_KEY'):
            message = message.replace(os.environ['OPENAI_API_KEY'],'[REDACTED]')
        print(f'ERROR: {message}',file=sys.stderr)
        raise SystemExit(1)
