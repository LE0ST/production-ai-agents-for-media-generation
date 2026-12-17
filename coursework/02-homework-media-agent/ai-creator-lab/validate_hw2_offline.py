"""Offline checks for the AI Creator Lab v2 notebook; no cloud imports or calls."""
import ast
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

from pydantic import BaseModel, StrictBool, ValidationError, model_validator

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "hw2-ai-creator-lab.ipynb"
nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
sources = ["".join(c["source"]) for c in nb["cells"]]
def source(marker):
    matches = [s for s in sources if marker in s]
    assert len(matches) == 1, marker
    return matches[0]
def selected(source_text, names, extra=None):
    tree = ast.parse(source_text)
    body = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            body.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets):
            body.append(node)
        elif extra and extra(node):
            body.append(node)
    exec(compile(ast.Module(body=body, type_ignores=[]), "<isolated>", "exec"), env)

env = {"BaseModel": BaseModel, "StrictBool": StrictBool, "model_validator": model_validator, "Literal": Literal}
selected(source('PROJECT_NAME ='), {'CHARACTER_STYLE', 'SCENES'})
selected(source('MAX_IMAGES_PER_JOB ='), {'validate_scene_selection'})
selected(source('class StoryboardChecks'), {'StoryboardChecks', 'Review'})
selected(source('RECOVERY_GUIDANCE ='), {'RECOVERY_GUIDANCE', 'build_prompt', 'validate_batch_ids', 'validate_run_state'}, lambda n: isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute) and isinstance(n.value.func.value, ast.Name) and n.value.func.value.id == 'RECOVERY_GUIDANCE' and n.value.func.attr == 'update')
Review, Board = env['Review'], env['StoryboardChecks']
fields = {k: True for k in Review.model_fields if k not in {'scene_id', 'scene4', 'verdict', 'problems', 'fix'}}
board = {k: True for k in Board.model_fields}
def review(scene=4, verdict='PASS', **overrides):
    data = dict(fields, scene_id=scene, scene4=dict(board) if scene == 4 else None, verdict=verdict, problems=[] if verdict == 'PASS' else ['Visible defect'], fix='' if verdict == 'PASS' else 'Correct the visible defect')
    data.update(overrides)
    return Review(**data)

class OfflineTests(unittest.TestCase):
    def test_notebook_and_worker_compile(self):
        self.assertEqual(nb['nbformat'], 4)
        for i, c in enumerate(nb['cells']):
            if c['cell_type'] == 'code':
                compile(sources[i], f'cell {i}', 'exec', ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        compile((ROOT/'job_gen_hw2.py').read_text(encoding='utf-8'), 'worker', 'exec')
    def test_config_single_and_defaults(self):
        all_nodes = [x for c in nb['cells'] if c['cell_type']=='code' for x in ast.walk(ast.parse(''.join(c['source']))) if isinstance(x, ast.Assign)]
        for name in ['SCENE_IDS_TO_RUN','CONFIRM_GPU_RUN','MAX_IMAGES_PER_JOB','MAX_RETRIES_PER_SCENE','WIDTH','HEIGHT','NUM_INFERENCE_STEPS','GUIDANCE_SCALE','GPU','PRICING']:
            assigns = [n for n in all_nodes if any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]
            self.assertEqual(len(assigns), 1, name)
        self.assertIn('CONFIRM_GPU_RUN = False', source('MAX_IMAGES_PER_JOB ='))
        self.assertIn('SCENE_IDS_TO_RUN = [1, 2, 3, 5, 7]', source('MAX_IMAGES_PER_JOB ='))
    def test_scenes_prompts_guidance_and_fixes(self):
        self.assertEqual(set(env['SCENES']), set(range(1, 11)))
        self.assertEqual(set(env['RECOVERY_GUIDANCE']), set(range(1, 11)))
        for i in range(1,11):
            p = env['build_prompt'](i, 'detail', 'fix marker')
            self.assertIn(env['CHARACTER_STYLE'], p)
            self.assertIn(env['RECOVERY_GUIDANCE'][i], p)
            self.assertIn('fix marker', p)
            if i != 4: self.assertNotIn('SCENE 4 — STORYBOARDING', p)
        with self.assertRaises(ValueError): env['build_prompt'](11, '')
    def test_selection(self):
        for ids in ([], [1,1], [11], [True]):
            with self.assertRaises(ValueError): env['validate_scene_selection'](ids)
        env['validate_scene_selection'](list(range(1,11)))
    def test_batches(self):
        for size in range(1,5): env['validate_batch_ids'](list(range(size)), 4)
        for ids in ([], [1,2,3,4,5], [1,1]):
            with self.assertRaises(ValueError): env['validate_batch_ids'](ids, 4)
    def test_review(self):
        review(); review(1)
        review(verdict='RETRY', single_fox=False)
        bad = [dict(scene4=None), dict(single_fox=False), dict(scene4={**board, 'sheet_is_flat':False}), dict(scene4={k:v for k,v in board.items() if k!='sheet_is_flat'}), dict(single_fox=None), dict(single_fox='true'), dict(verdict='RETRY', problems=['bad'], fix='fix'), dict(verdict='RETRY',single_fox=False,problems=[' '],fix='fix'), dict(verdict='RETRY',single_fox=False,problems=['bad'],fix=' ')]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValidationError): review(**kwargs)
        with self.assertRaises(ValidationError): review(1, scene4=board)
    def test_run_state(self):
        validate = env['validate_run_state']
        def state(records, reviews): return SimpleNamespace(records=records, reviews=reviews)
        rec = lambda attempt, path: {'attempt':attempt, 'path':path}
        passing, retry = review(), review(verdict='RETRY', single_fox=False)
        self.assertTrue(validate(state({4:[rec(1,'a')]},{'a':passing}),[4],1)['valid'])
        out=validate(state({4:[rec(1,'a'),rec(2,'b')]},{'a':retry,'b':retry}),[4],1)
        self.assertTrue(out['valid']); self.assertEqual(out['scenes'][0]['status'],'PENDING')
        for records, reviews in [({},{}),({4:[rec(1,'a')]},{}),({4:[rec(1,'a'),rec(1,'b')]},{'a':retry,'b':retry}),({4:[rec(1,'a'),rec(2,'b')]},{'a':passing,'b':retry}),({4:[rec(1,'a'),rec(2,'b')]},{'a':retry}),({4:[rec(1,'a'),rec(2,'b'),rec(3,'c')]},{'a':retry,'b':retry,'c':retry})]:
            self.assertFalse(validate(state(records,reviews),[4],1)['valid'])
    def test_tool_guards_static(self):
        s=source('async def generate_batch')
        self.assertEqual(s.count('validate_batch_ids(scene_ids, MAX_IMAGES_PER_JOB)'),2)
        for token in ['previous_review is None','previous_review.verdict != "RETRY"','1 + MAX_RETRIES_PER_SCENE','SEED_START + item.scene_id - 1 + RETRY_SEED_OFFSET']:
            self.assertIn(token,s)
        self.assertIn('result.output.scene_id != scene_id', source('class StoryboardChecks'))
        self.assertIn('with GPU_JOB_LOCK:', source('def run_gpu_batch'))

class ReliabilityTests(unittest.TestCase):
    def test_preemption_records(self):
        namespace = {}
        tree = ast.parse(source('def is_preempted'))
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'is_preempted')
        exec(compile(ast.Module(body=[node],type_ignores=[]),'<preemption>','exec'),namespace)
        check=namespace['is_preempted']
        for state, code, expected in [('ERROR','Preempted',True),('FAILED','Preempted',True),('FAILED','ContainerFailed',False),('COMPLETED','Preempted',False),('UNKNOWN','Preempted',False)]:
            self.assertEqual(check(SimpleNamespace(status=state,record={'status':{'state_details':{'code':code}}})),expected)
        self.assertFalse(check(SimpleNamespace(status='ERROR',record=None)))

    def test_backend_selection_and_fail_fast(self):
        import importlib.util
        from unittest.mock import MagicMock, patch
        spec=importlib.util.spec_from_file_location('hw2_worker',ROOT/'job_gen_hw2.py')
        worker=importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)
        class FakeTorch:
            __version__='test'; float32='float32'; version=SimpleNamespace(cuda='mock')
            def __init__(self, passes):
                self.backends=SimpleNamespace(cudnn=SimpleNamespace(enabled=True,version=lambda: 'mock'))
                self.cuda=SimpleNamespace(is_available=lambda:True,get_device_name=lambda _: 'mock',synchronize=lambda: None,empty_cache=lambda: None)
                self.nn=SimpleNamespace(Conv2d=lambda *a,**k: SimpleNamespace(to=lambda device: self.conv))
                self.passes=passes
            def randn(self,*a,**k): return object()
            def conv(self,x):
                if not self.passes[self.backends.cudnn.enabled]: raise RuntimeError('mock failure')
                return SimpleNamespace(shape=(1,64,64,64))
            def inference_mode(self):
                from contextlib import nullcontext
                return nullcontext()
        for passes, expected in [({True:True,False:True},False),({True:True,False:False},True),({True:False,False:True},False)]:
            fake=FakeTorch(passes); self.assertEqual(worker.diagnose_cuda(fake),expected); self.assertEqual(fake.backends.cudnn.enabled,expected)
        fake=FakeTorch({True:False,False:False})
        with self.assertRaises(RuntimeError): worker.diagnose_cuda(fake)
        worker_text=(ROOT/'job_gen_hw2.py').read_text(encoding='utf-8')
        self.assertLess(worker_text.index('    diagnose_cuda(torch)'),worker_text.index('    pipe = load_pipeline(spec)'))

    def test_download_validation_and_rollback(self):
        import importlib.util
        import tempfile
        import shutil
        from unittest.mock import patch
        from PIL import Image
        spec=importlib.util.spec_from_file_location('hw2_storage',ROOT/'hw2_storage.py')
        module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temporary:
            base=Path(temporary); fixture=base/'fixture'; fixture.mkdir()
            Image.new('RGB',(16,16),'red').save(fixture/'image-0.png')
            good=(fixture/'image-0.png').read_bytes()
            metrics={'width':16,'height':16,'seeds':[7],'latency_s':[1.0]}
            def execute(case):
                folder=base/case; folder.mkdir(); out=folder/'jobs'/'job'; images=folder/'images'
                (fixture/'image-0.png').write_bytes(good)
                (fixture/'metrics.json').write_text(json.dumps(metrics),encoding='utf-8')
                if case=='corrupt': (fixture/'image-0.png').write_bytes(b'bad')
                if case=='size': Image.new('RGB',(2,2)).save(fixture/'image-0.png')
                if case=='json': (fixture/'metrics.json').write_text('{',encoding='utf-8')
                if case=='latency': (fixture/'metrics.json').write_text(json.dumps({**metrics,'latency_s':[]}),encoding='utf-8')
                def download(*args):
                    name=Path(args[-1]).name
                    if case=='missing' and name.endswith('.png'): return
                    if case=='failure' and name=='metrics.json': raise RuntimeError('network mock')
                    shutil.copyfile(fixture/name,args[-1])
                with patch.object(module,'s3',side_effect=download), patch('shutil.copyfileobj', side_effect=OSError('publish failure') if case=='publish' else None, wraps=None if case=='publish' else shutil.copyfileobj):
                    if case=='valid':
                        result=module.download_verified_job('bucket','job',[{'seed':7,'scene_id':4,'attempt':1}],16,16,out,images)
                        self.assertEqual(result['seeds'],[7]); self.assertTrue((images/'scene-04-attempt-01.png').is_file())
                    else:
                        with self.assertRaises(Exception): module.download_verified_job('bucket','job',[{'seed':7,'scene_id':4,'attempt':1}],16,16,out,images)
                        self.assertFalse(out.exists()); self.assertFalse(any(images.glob('*.png')))
                        self.assertFalse(any((folder/'jobs').glob('.job-stage-*')))
            for case in ('valid','missing','corrupt','size','json','latency','failure','publish'):
                with self.subTest(case=case): execute(case)

    def test_notebook_nbformat_when_available(self):
        try: import nbformat
        except ImportError: self.skipTest('nbformat is not installed')
        nbformat.validate(nbformat.read(NOTEBOOK,as_version=4))

if __name__ == '__main__': unittest.main(verbosity=2)
