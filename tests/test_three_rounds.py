"""Exercise the real Bash driver with fake prediction/scoring modules, offline."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

STUB = r'''
import json,os,sys
from pathlib import Path
args=sys.argv[1:]
if args[:1]!=['-m']:
    os.execv(sys.executable,[sys.executable]+args)
module=args[1]
def get(flag): return args[args.index(flag)+1]
benchmark=json.loads(Path(get('--benchmark')).read_text())
output=Path(get('--out'))
number=int(output.parent.name.removeprefix('run-'))
with Path(os.environ['FAKE_TRACE']).open('a') as stream:
    stream.write(('P' if module=='eval.predict' else 'S')+str(number)+'\n')
if module=='eval.predict':
    assert '--resume' in args and get('--terminus-environment')=='local'
    assert get('--model')=='deepseek-v4.1-flash'
    items=[dict(id=r['id'],response='answer') for r in benchmark]
    if os.environ.get('MISSING_ROUND')==str(number):items.pop()
    output.write_text(''.join(json.dumps(r)+'\n' for r in items))
else:
    assert module=='eval.score' and os.environ['JUDGE_LLM_MODEL']=='gpt-5.5'
    score=(number-1)/2
    items=[dict(id=r['id'],response='answer',score=score,correct=score>=0.8) for r in benchmark]
    if os.environ.get('BROKEN_JUDGE'):
        items[0]['judged_response']='Evaluation error: 403 User has been banned'
    Path(get('--samples-out')).write_text(json.dumps(items))
    output.write_text(json.dumps(dict(num_predictions=15,num_matched=15,num_missing=0,
        overall={'Average Score':score,'Accuracy (%)':100.0 if score>=0.8 else 0.0,'Details':{'total':15}})))
'''


class BashDriverTests(unittest.TestCase):
    def setup_run(self,root):
        program=root/'fake-python'
        program.write_text('#!'+sys.executable+'\n'+STUB)
        program.chmod(0o755)
        env={**os.environ,'PYTHON_BIN':str(program),'OPENAI_API_KEY':'test-key',
             'OPENAI_BASE_URL':'https://example.invalid/v1','FAKE_TRACE':str(root/'trace')}
        return root/'campaign',env

    def run_driver(self,output,env):
        return subprocess.run(['bash',str(ROOT/'run_three_rounds.sh'),'--results-dir',str(output),
            '--no-recording'],env=env,cwd=ROOT,capture_output=True,text=True,timeout=90)

    def test_prediction_phase_precedes_scoring_and_resume_skips_valid_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            output,env=self.setup_run(root)
            result=self.run_driver(output,env)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            self.assertEqual((root/'trace').read_text().splitlines(),['P1','P2','P3','S1','S2','S3'])
            summary=json.loads((output/'summary.json').read_text())
            self.assertEqual(summary['completed_rounds'],3)
            self.assertEqual(summary['across_rounds']['average_score']['mean'],0.5)
            self.assertAlmostEqual(summary['across_rounds']['average_score']['sample_sem'],0.5/(3**0.5))
            self.assertEqual(len((output/'per_task.csv').read_text().splitlines()),46)
            result=self.run_driver(output,env)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            self.assertEqual((root/'trace').read_text().splitlines().count('S1'),1)
            self.assertNotIn('test-key',(output/'manifest.json').read_text())

    def test_missing_predictions_prevent_any_scoring(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            output,env=self.setup_run(root)
            result=self.run_driver(output,{**env,'MISSING_ROUND':'2'})
            self.assertNotEqual(result.returncode,0)
            self.assertEqual((root/'trace').read_text().splitlines(),['P1','P2'])
            self.assertFalse((output/'summary.json').exists())

    def test_judge_api_failure_does_not_become_a_zero_score_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            output,env=self.setup_run(root)
            result=self.run_driver(output,{**env,'BROKEN_JUDGE':'1'})
            self.assertNotEqual(result.returncode,0)
            self.assertEqual((root/'trace').read_text().splitlines(),['P1','P2','P3','S1'])
            self.assertFalse((output/'summary.json').exists())

    def test_campaign_lock_prevents_duplicate_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            output,env=self.setup_run(root)
            output.mkdir()
            with (output/'campaign.lock').open('w') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                result=self.run_driver(output,env)
            self.assertNotEqual(result.returncode,0)
            self.assertFalse((root/'trace').exists())


if __name__=='__main__':
    unittest.main()
