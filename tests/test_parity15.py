"""Offline checks; no Docker daemon or model requests are used."""
import asyncio
import importlib.util
import json
import os
from contextlib import ExitStack, redirect_stdout
import io
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'physci-deepresearch'))
from eval.agents.terminus2 import Terminus2Agent, terminus_options
from eval.data import Sample

runner_path = ROOT/'physci-deepresearch/scripts/parity15.py'
compare = None
if runner_path.is_file():
    spec = importlib.util.spec_from_file_location('compare15', runner_path)
    compare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compare)


@unittest.skipIf(compare is None, 'Optional three-round launcher was removed; testing the direct agent instead')
class CompareTests(unittest.TestCase):
    def test_each_entry_runs_only_its_own_three_rounds(self):
        for side, directory in (('original','physci-deepresearch'),('harbor','adapters')):
            with self.subTest(side=side), tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
                root = Path(temporary)
                repo = root/directory
                repo.mkdir()
                cache = root/'cache'
                cache.mkdir()
                (cache/'manifest.json').write_text('{}')
                names = {f'physci-{i:03d}':'test' for i in range(1,16)}
                stack.enter_context(patch.object(compare,'ROOT',root))
                stack.enter_context(patch.dict(os.environ,OPENAI_API_KEY='dummy'))
                stack.enter_context(patch.object(compare,'load_subset',return_value=(root/'adapters/src/physcibench',root/'dataset',names)))
                stack.enter_context(patch.object(compare,'validate_original',return_value=(root/'physci-deepresearch','source-hash')))
                stack.enter_context(patch.object(compare,'cache_inputs',return_value=('',b'','image','digest')))
                warm = stack.enter_context(patch.object(compare,'warm_cache',return_value=cache))
                stack.enter_context(patch.object(compare,'make_config',return_value={}))
                stack.enter_context(patch.object(compare,'api_preflight'))
                stack.enter_context(patch.object(compare,'canary'))
                def rows(*args):
                    number = args[-1]
                    return [dict(side=side,round=number,task=name,category='test',score=1.0,
                                 correct=True,source='test') for name in names]
                original = stack.enter_context(patch.object(compare,'run_original_round',side_effect=rows))
                harbor = stack.enter_context(patch.object(compare,'run_harbor_round',side_effect=rows))
                with redirect_stdout(io.StringIO()):
                    compare.main(['--side',side])
                self.assertEqual(original.call_count,3 if side=='original' else 0)
                self.assertEqual(harbor.call_count,3 if side=='harbor' else 0)
                warm.assert_called_once_with(repo,root/'dataset',names)
                campaign = repo/'parity-runs/deepseek-flash-gpt55-3rounds'
                result = json.loads((campaign/'summary.json').read_text())
                self.assertEqual(result['planned_side_rounds'],3)
                self.assertEqual(result['completed_side_rounds'],3)
                self.assertEqual(result['judge_model'],'gpt-5.5')
                self.assertEqual(set(result['across_rounds']),{side})

    def test_benchmark_and_cache_plan(self):
        _, dataset, names = compare.load_subset(ROOT)
        compare.validate_original(dataset, names)
        dockerfile, _, image, _ = compare.cache_inputs(dataset, names)
        self.assertIn('tmux asciinema ripgrep', dockerfile)
        self.assertNotIn('npm', dockerfile)
        self.assertNotIn('codex', dockerfile)
        self.assertIn('terminus2', image)
        with patch.dict(os.environ, OPENAI_BASE_URL='https://example.invalid/v1',
                        PREDICT_LLM_MODEL='deepseek-v4.1-flash'):
            config = compare.make_config(dataset, names, Path('/tmp/example-jobs'))
        agent = config['agents'][0]
        self.assertEqual(agent['name'], 'terminus-2')
        self.assertEqual(agent['model_api_format'], 'openai_chat_completions')
        self.assertEqual(agent['kwargs'], terminus_options())
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, PREDICT_LLM_MODEL='deepseek-v4.1-flash'):
            command = list(map(str, compare.original_command(ROOT/'physci-deepresearch', Path(directory), image)))
            self.assertIn('terminus-2', command)
            self.assertFalse(any('codex' in value for value in command))

    def test_real_terminus_constructor(self):
        from harbor.agents.terminus_2.terminus_2 import Terminus2
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, OPENAI_API_KEY='dummy'), \
             patch.object(Terminus2, '_init_llm', return_value=MagicMock()) as init:
            agent = Terminus2(logs_dir=Path(directory), model_name='deepseek-v4.1-flash',
                base_url='https://example.invalid/v1', model_api_key_name='OPENAI_API_KEY',
                model_api_format='openai_chat_completions', skip_model_parsing=True, **terminus_options())
            self.assertEqual(agent.name(), 'terminus-2')
            self.assertFalse(init.call_args.kwargs['use_responses_api'])
            self.assertEqual(agent.options.max_turns, 80)

    def test_scoring_errors_and_summary(self):
        _, _, names = compare.load_subset(ROOT)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'judgments.json'
            data = [dict(id=name, score=0.0, correct=False) for name in names]
            path.write_text(json.dumps(data))
            self.assertEqual(len(compare.checked_judgments(path,names,1,'original')),15)
            data[0]['judged_response'] = 'Evaluation error: unavailable'
            path.write_text(json.dumps(data))
            with self.assertRaises(RuntimeError):
                compare.checked_judgments(path,names,1,'original')
            rows = [dict(side=side, round=n, task=name, category=names[name], score=0.5,
                         correct=False, source='test')
                    for side in ('original','harbor') for n in range(1,4) for name in names]
            with patch.dict(os.environ, PREDICT_LLM_MODEL='deepseek-v4.1-flash',
                            JUDGE_LLM_MODEL='gpt-5.5', OPENAI_BASE_URL='https://example.invalid/v1'):
                result = compare.summarize(Path(directory), rows)
            self.assertEqual(result['completed_side_rounds'],6)
            self.assertEqual(result['harbor_minus_original']['average_score'],0)
            self.assertEqual(result['agent'],'terminus-2')


class RunnerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch('eval.agents.terminus2.subprocess.run',
                                return_value=SimpleNamespace(returncode=0)))

    async def test_missing_image_fails_before_predicting(self):
        with patch('eval.agents.terminus2.subprocess.run',return_value=SimpleNamespace(returncode=1)):
            with self.assertRaisesRegex(ValueError,'image is unavailable'):
                Terminus2Agent(model='test',files_dir='/tmp',logs_dir='/tmp',image='missing',
                    base_url='https://example.invalid/v1',api_key='dummy',prompt_template='/not-read')

    async def run_case(self, fail=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = root/'files'
            files.mkdir()
            (files/'input.txt').write_text('input data')
            runner = Terminus2Agent(model='deepseek-v4.1-flash', files_dir=files,
                logs_dir=root/'logs', image='test-terminus-image', base_url='https://example.invalid/v1',
                api_key='dummy-secret', prompt_template=ROOT/'physci-deepresearch/config/parity-prompt.txt')
            sample = Sample(id='test', raw_question='Read the file.', files=['input.txt'],
                            correct_answer='GROUND_TRUTH_MUST_NOT_REACH_AGENT')
            environment = MagicMock()
            for name in ('start','upload_dir','stop'):
                setattr(environment,name,AsyncMock())
            environment.exec = AsyncMock(return_value=SimpleNamespace(return_code=0))
            async def download(source, destination):
                Path(destination).write_text('OK')
            environment.download_file = AsyncMock(side_effect=download)
            agent = MagicMock()
            agent.setup = AsyncMock()
            agent.run = AsyncMock(side_effect=TimeoutError('test timeout') if fail else None)
            agent._session = SimpleNamespace(stop=AsyncMock())
            with patch.dict(os.environ, OPENAI_API_KEY='dummy-secret'), \
                 patch('harbor.environments.docker.docker.DockerEnvironment', return_value=environment) as env_class, \
                 patch('harbor.agents.terminus_2.terminus_2.Terminus2', return_value=agent) as agent_class:
                result = await runner.predict(sample)
            self.assertEqual(result,None if fail else 'OK')
            self.assertEqual(agent_class.call_args.kwargs['model_api_format'],'openai_chat_completions')
            for key,value in terminus_options().items():
                self.assertEqual(agent_class.call_args.kwargs[key],value)
            self.assertEqual(env_class.call_args.kwargs['task_env_config'].docker_image,'test-terminus-image')
            environment.stop.assert_awaited_once_with(delete=True)
            agent._session.stop.assert_awaited_once()
            prompt = agent.run.call_args.args[0]
            self.assertNotIn(sample.correct_answer,prompt)
            self.assertIn('files/input.txt',prompt)
            for path in (root/'logs').rglob('*.json'):
                self.assertNotIn('dummy-secret',path.read_text())
            if fail:
                self.assertTrue(list((root/'logs').rglob('error.txt')))

    async def test_runner_uses_shared_harness_and_cleans_up(self):
        await self.run_case()

    async def test_failure_is_not_a_prediction(self):
        await self.run_case(fail=True)

    async def test_attachment_path_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            runner = Terminus2Agent(model='test',files_dir=directory,logs_dir=Path(directory)/'logs',
                image='image',base_url='https://example.invalid/v1',api_key='dummy',
                prompt_template=ROOT/'physci-deepresearch/config/parity-prompt.txt')
            with self.assertRaises(ValueError):
                runner.prepare_workspace(Sample(id='test',files=['../secret']),Path(directory))


if __name__ == '__main__':
    unittest.main()
