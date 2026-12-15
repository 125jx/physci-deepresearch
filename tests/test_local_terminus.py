"""Offline tests, including the real Terminus-2 loop on a real local tmux."""
import asyncio
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from eval.agents.local_terminal import LocalTerminalEnvironment, local_agent_class
from eval.agents.terminus2 import Terminus2Agent
from eval.data import Sample
from eval.predict import _parse_args

ROOT = Path(__file__).resolve().parents[1]


class LocalConfigTests(unittest.TestCase):
    def test_cli_accepts_local_without_image(self):
        args = _parse_args(['--agent','terminus-2','--terminus-environment','local',
                            '--terminus-no-recording','--model','deepseek-v4.1-flash'])
        self.assertEqual(args.terminus_environment,'local')
        self.assertIsNone(args.terminus_image)

    def test_local_keeps_the_original_agent_loop(self):
        from harbor.agents.terminus_2.terminus_2 import Terminus2
        self.assertIs(local_agent_class().run,Terminus2.run)

    def test_local_never_inspects_docker(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch('eval.agents.terminus2.os.geteuid',return_value=1000), \
             patch.object(LocalTerminalEnvironment,'check_dependencies'), \
             patch('eval.agents.terminus2.subprocess.run',side_effect=AssertionError('Docker called')):
            runner = Terminus2Agent(model='test',files_dir=directory,logs_dir=Path(directory)/'logs',
                base_url='https://example.invalid/v1',api_key='dummy',environment='local',
                record_terminal_session=False,prompt_template=ROOT/'config/parity-prompt.txt')
            self.assertEqual(runner.environment,'local')
            self.assertFalse(runner.options['record_terminal_session'])

    def test_missing_tools_fail_without_attempting_installation(self):
        with patch('eval.agents.local_terminal.shutil.which',return_value=None):
            with self.assertRaisesRegex(ValueError,'Missing local terminal tools'):
                LocalTerminalEnvironment.check_dependencies(False)


@unittest.skipUnless(shutil.which('tmux') and shutil.which('bash'),'tmux and bash required')
class LocalTerminalTests(unittest.IsolatedAsyncioTestCase):
    async def make_environment(self, root):
        from harbor.models.trial.paths import TrialPaths
        paths = TrialPaths(root)
        paths.mkdir()
        workspace = root/'workspace'
        workspace.mkdir()
        environment = LocalTerminalEnvironment(workspace=workspace,trial_paths=paths,session_id='test')
        await environment.start()
        return environment

    async def test_command_environment_timeout_and_cleanup(self):
        with tempfile.TemporaryDirectory(prefix='physci local ') as directory:
            with patch.dict(os.environ,OPENAI_API_KEY='test-secret',OTHER_TOKEN='another-secret'):
                environment = await self.make_environment(Path(directory))
            socket = environment._socket_dir
            try:
                result = await environment.exec('printf "%s" "$PWD"; test -z "$OPENAI_API_KEY"; test -z "$OTHER_TOKEN"')
                self.assertEqual(result.return_code,0)
                self.assertEqual(result.stdout,str(environment.workspace))
                with self.assertRaises(asyncio.TimeoutError):
                    await environment.exec('sleep 60',timeout_sec=0.1)
                self.assertFalse(environment._active)
                with self.assertRaises(ValueError):
                    await environment.upload_file(ROOT/'config/parity-prompt.txt','/outside-the-sample')
            finally:
                await environment.stop()
            self.assertFalse(socket.exists())

    async def test_private_servers_do_not_share_session_names_or_commands(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            one = await self.make_environment(Path(first))
            two = await self.make_environment(Path(second))
            try:
                self.assertNotEqual(one._socket_dir,two._socket_dir)
                for environment in (one,two):
                    result = await environment.exec("tmux new-session -d -s same-name")
                    self.assertEqual(result.return_code,0)
                await one.stop()
                result = await two.exec('tmux has-session -t same-name')
                self.assertEqual(result.return_code,0)
            finally:
                if one._socket_dir.exists():
                    await one.stop()
                await two.stop()

    async def test_real_agent_loop_and_parser_with_stubbed_model(self):
        from harbor.agents.terminus_2.terminus_2 import Terminus2
        from harbor.llms.base import BaseLLM, LLMResponse

        class FakeLLM(BaseLLM):
            def __init__(self):
                self.calls = 0

            def get_model_context_limit(self):
                return 131072

            def get_model_output_limit(self):
                return 8192

            async def call(self,*args,**kwargs):
                self.calls += 1
                if self.calls>3:
                    raise AssertionError('Agent did not finish the terminal task')
                return LLMResponse(content=json.dumps({
                    'analysis':'Write the answer using the terminal.', 'plan':'Create response.txt.',
                    'commands':([{'keystrokes':"printf OK > response.txt\n",'duration':0.1}]
                                if self.calls==1 else []), 'task_complete':True}))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = root/'inputs'
            files.mkdir()
            (files/'attachment.txt').write_text('Only the attachment should be copied.')
            model = FakeLLM()
            with patch.object(Terminus2,'_init_llm',return_value=model), \
                 patch('eval.agents.terminus2.os.geteuid',return_value=1000), \
                 patch.dict(os.environ,OPENAI_API_KEY='dummy-secret'):
                runner = Terminus2Agent(model='deepseek-v4.1-flash',files_dir=files,
                    logs_dir=root/'logs',environment='local',base_url='https://example.invalid/v1',
                    api_key='dummy-secret',record_terminal_session=False,timeout=30,
                    prompt_template=ROOT/'config/parity-prompt.txt')
                sample = Sample(id='canary',raw_question='Write OK into response.txt.',
                    files=['attachment.txt'],correct_answer='GROUND_TRUTH_SHOULD_NOT_BE_IN_PROMPT')
                answer = await asyncio.wait_for(runner.predict(sample),timeout=60)
            self.assertEqual(answer,'OK')
            self.assertGreaterEqual(model.calls,2)  # Includes Terminus-2's completion confirmation.
            attempt = next((root/'logs').iterdir())
            self.assertNotIn(sample.correct_answer,(attempt/'prompt.txt').read_text())
            self.assertTrue((attempt/'agent/trajectory.json').exists())
            self.assertEqual(json.loads((attempt/'run.json').read_text())['environment'],'local')
            self.assertNotIn('dummy-secret',(attempt/'run.json').read_text())


if __name__=='__main__':
    unittest.main()
