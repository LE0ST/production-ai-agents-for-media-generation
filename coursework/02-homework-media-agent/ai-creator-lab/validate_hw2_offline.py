"""Offline unit and integration checks for AI Creator Lab (no cloud calls or GPU spend)."""

import ast
import importlib.util
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from contextlib import nullcontext
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hw2_storage  # noqa: E402
from ai_creator_lab import (  # noqa: E402
    CHARACTER_STYLE,
    PNG_IEND_TRAILER,
    RECOVERY_GUIDANCE,
    SCENES,
    CreatorState,
    Review,
    RunConfig,
    ScenePrompt,
    StoryboardChecks,
    build_judge_prompt,
    build_media_instructions,
    build_prompt,
    build_run_manifest,
    download_verified_job,
    get_s3_endpoint,
    is_preempted,
    prepare_initial_batch,
    prepare_retry_batch,
    redact_error_text,
    s3,
    sha256_file,
    validate_batch_ids,
    validate_png_file,
    validate_run_state,
    validate_scene_selection,
)

NOTEBOOK = ROOT / "hw2-ai-creator-lab.ipynb"
nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
sources = ["".join(cell["source"]) for cell in nb["cells"]]


def source(marker: str) -> str:
    matches = [text for text in sources if marker in text]
    assert len(matches) == 1, marker
    return matches[0]


fields = {
    key: True
    for key in Review.model_fields
    if key not in {"scene_id", "scene4", "verdict", "problems", "fix"}
}
board = dict.fromkeys(StoryboardChecks.model_fields, True)


def make_review(scene: int = 4, verdict: str = "PASS", **overrides) -> Review:
    data = dict(
        fields,
        scene_id=scene,
        scene4=dict(board) if scene == 4 else None,
        verdict=verdict,
        problems=[] if verdict == "PASS" else ["Visible defect"],
        fix="" if verdict == "PASS" else "Correct the visible defect",
    )
    data.update(overrides)
    return Review(**data)


def make_fake_torch(passes: dict[bool, bool]):
    class FakeTorch:
        __version__ = "test"
        float32 = "float32"
        version = SimpleNamespace(cuda="mock")

        def __init__(self) -> None:
            self.backends = SimpleNamespace(
                cudnn=SimpleNamespace(enabled=True, version=lambda: "mock")
            )
            self.cuda = SimpleNamespace(
                is_available=lambda: True,
                get_device_name=lambda _: "mock",
                synchronize=lambda: None,
                empty_cache=lambda: None,
            )
            self.nn = SimpleNamespace(
                Conv2d=lambda *args, **kwargs: SimpleNamespace(to=lambda device: self.conv)
            )
            self.passes = passes

        def randn(self, *args, **kwargs):
            return object()

        def conv(self, x):
            if not self.passes[self.backends.cudnn.enabled]:
                raise RuntimeError("mock failure")
            return SimpleNamespace(shape=(1, 64, 64, 64))

        def inference_mode(self):
            return nullcontext()

    return FakeTorch()


class OfflineTests(unittest.TestCase):
    """Domain, schema, prompt, config, and thin-notebook verification."""

    def test_notebook_and_worker_compile(self) -> None:
        self.assertEqual(nb["nbformat"], 4)
        for index, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                compile(sources[index], f"cell {index}", "exec", ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
                self.assertEqual(cell.get("outputs", []), [])
                self.assertIsNone(cell.get("execution_count"))
        compile((ROOT / "job_gen_hw2.py").read_text(encoding="utf-8"), "worker", "exec")

    def test_notebook_is_thin_and_guarded(self) -> None:
        bootstrap = source("from ai_creator_lab import")
        for forbidden_print in ('print("HW2_DIR:"', 'print("CODE:"', 'print("BUCKET:"'):
            self.assertNotIn(forbidden_print, bootstrap)

        config_cell = source("CONFIRM_GPU_RUN = False")
        self.assertIn("CONFIRM_JUDGE_RUN = False", config_cell)
        self.assertIn("SCENE_IDS_TO_RUN = [1, 2, 3, 5, 7]", config_cell)

        all_assigns = [
            node
            for cell in nb["cells"]
            if cell["cell_type"] == "code"
            for node in ast.walk(ast.parse("".join(cell["source"])))
            if isinstance(node, ast.Assign)
        ]
        for name in ("SCENE_IDS_TO_RUN", "CONFIRM_GPU_RUN", "CONFIRM_JUDGE_RUN", "CONFIG"):
            assigns = [
                node
                for node in all_assigns
                if any(
                    isinstance(target, ast.Name) and target.id == name for target in node.targets
                )
            ]
            self.assertEqual(len(assigns), 1, name)

        judge_eval_cell = source("if not CONFIRM_JUDGE_RUN:")
        self.assertIn("await judge_image", judge_eval_cell)
        self.assertIn("if not CONFIRM_GPU_RUN:", source("def run_gpu_batch"))
        self.assertIn("if not CONFIRM_GPU_RUN:", source("state = CreatorState()"))

    def test_run_config_and_builders(self) -> None:
        cfg = RunConfig()
        self.assertEqual(cfg.scene_ids, (1, 2, 3, 5, 7))
        self.assertFalse(cfg.confirm_gpu_run)
        self.assertFalse(cfg.confirm_judge_run)
        self.assertEqual(cfg.spot_rate_usd_per_hour, 2.07)

        payload = cfg.build_worker_request(
            [{"prompt": "fox", "seed": 7}],
            out="/data/jobs/test-job",
        )
        self.assertEqual(payload["kind"], "images")
        self.assertEqual(payload["seeds"], [7])
        self.assertEqual(payload["width"], 512)
        self.assertEqual(payload["out"], "/data/jobs/test-job")

        manifest_cfg = cfg.to_manifest_config()
        self.assertEqual(manifest_cfg["spot_rate_usd_per_hour"], 2.07)
        self.assertEqual(manifest_cfg["retry_seed_offset"], 100)

        for bad_kwargs in (
            {"width": 0},
            {"height": True},
            {"guidance_scale": -1.0},
            {"spot_rate_usd_per_hour": float("nan")},
            {"scene_ids": (99,)},
        ):
            with self.subTest(bad_kwargs=bad_kwargs), self.assertRaises(ValueError):
                RunConfig(**bad_kwargs)

    def test_scenes_prompts_guidance_and_fixes(self) -> None:
        self.assertEqual(set(SCENES), set(range(1, 11)))
        self.assertEqual(set(RECOVERY_GUIDANCE), set(range(1, 11)))
        for scene_id in range(1, 11):
            prompt = build_prompt(scene_id, "detail", "fix marker")
            self.assertIn(CHARACTER_STYLE, prompt)
            self.assertIn(RECOVERY_GUIDANCE[scene_id], prompt)
            self.assertIn("fix marker", prompt)
            if scene_id != 4:
                self.assertNotIn("SCENE 4 — STORYBOARDING", prompt)

        for bad_id in (11, True):
            with self.assertRaises(ValueError):
                build_prompt(bad_id, "")

        judge_prompt = build_judge_prompt(4, "full prompt")
        self.assertIn("Scene ID: 4", judge_prompt)
        self.assertIn("Full generation prompt: full prompt", judge_prompt)

        instructions = build_media_instructions([1, 5])
        self.assertIn("[1, 5]", instructions)
        self.assertIn('"5"', instructions)
        self.assertNotIn('"8"', instructions)

    def test_selection_and_batches(self) -> None:
        for ids in ([], [1, 1], [11], [True]):
            with self.assertRaises(ValueError):
                validate_scene_selection(ids)
        self.assertEqual(validate_scene_selection(list(range(1, 11))), list(range(1, 11)))

        for size in range(1, 5):
            validate_batch_ids(list(range(size)), 4)
        for ids in ([], [1, 2, 3, 4, 5], [1, 1], [True]):
            with self.assertRaises(ValueError):
                validate_batch_ids(ids, 4)

    def test_review(self) -> None:
        make_review()
        make_review(1)
        make_review(verdict="RETRY", single_fox=False)
        bad_cases = [
            {"scene4": None},
            {"single_fox": False},
            {"scene4": {**board, "sheet_is_flat": False}},
            {"scene4": {k: v for k, v in board.items() if k != "sheet_is_flat"}},
            {"single_fox": None},
            {"single_fox": "true"},
            {"verdict": "RETRY", "problems": ["bad"], "fix": "fix"},
            {"verdict": "RETRY", "single_fox": False, "problems": [" "], "fix": "fix"},
            {"verdict": "RETRY", "single_fox": False, "problems": ["bad"], "fix": " "},
        ]
        for kwargs in bad_cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValidationError):
                make_review(**kwargs)
        with self.assertRaises(ValidationError):
            make_review(1, scene4=board)

    def test_batch_preparation_state_and_manifest(self) -> None:
        state = CreatorState()
        prepared = prepare_initial_batch(
            state,
            [ScenePrompt(scene_id=1, visual_details="warm desk lamp")],
            selected_ids=[1, 4],
        )
        self.assertEqual(len(prepared), 1)
        self.assertEqual(prepared[0]["attempt"], 1)
        self.assertEqual(prepared[0]["seed"], 7)

        with self.assertRaises(ValueError):
            prepare_initial_batch(
                state,
                [ScenePrompt(scene_id=9, visual_details="outside selection")],
                selected_ids=[1, 4],
            )

        with tempfile.TemporaryDirectory() as temporary:
            img1 = Path(temporary) / "scene-04-attempt-01.png"
            img2 = Path(temporary) / "scene-04-attempt-02.png"
            img1.write_bytes(b"first")
            img2.write_bytes(b"second")

            state.records[4] = [{"attempt": 1, "seed": 10, "prompt": "p1", "path": str(img1)}]
            with self.assertRaises(ValueError):
                prepare_retry_batch(state, [ScenePrompt(scene_id=4, visual_details="x")])

            state.reviews[str(img1)] = make_review(4, verdict="PASS")
            with self.assertRaises(ValueError):
                prepare_retry_batch(state, [ScenePrompt(scene_id=4, visual_details="x")])

            state.reviews[str(img1)] = make_review(
                4, verdict="RETRY", single_fox=False, fix="Add one fox only"
            )
            retry_items = prepare_retry_batch(
                state, [ScenePrompt(scene_id=4, visual_details="clear grid")]
            )
            self.assertEqual(retry_items[0]["attempt"], 2)
            self.assertEqual(retry_items[0]["seed"], 110)
            self.assertIn("Add one fox only", retry_items[0]["prompt"])

            state.records[4].append(
                {"attempt": 2, "seed": 110, "prompt": retry_items[0]["prompt"], "path": str(img2)}
            )
            state.reviews[str(img2)] = make_review(4, verdict="RETRY", single_fox=False)
            with self.assertRaises(ValueError):
                prepare_retry_batch(state, [ScenePrompt(scene_id=4, visual_details="x")])

            custom_cfg = RunConfig(scene_ids=(4,), spot_rate_usd_per_hour=3.6)
            manifest, gallery = build_run_manifest(
                state=state,
                selected_ids=[4],
                config=custom_cfg,
                job_summaries=[{"job_id": "job-1"}],
                job_elapsed_seconds=[100.0],
            )
            self.assertAlmostEqual(manifest["summary"]["estimated_gpu_cost_usd"], 0.1)
            self.assertEqual(manifest["scenes"]["4"]["attempts"][0]["sha256"], sha256_file(img1))
            self.assertEqual(len(gallery), 1)

    def test_run_state_validation_matrix(self) -> None:
        def state(records, reviews):
            return SimpleNamespace(records=records, reviews=reviews)

        def rec(attempt, path):
            return {"attempt": attempt, "path": path}

        passing = make_review()
        retry = make_review(verdict="RETRY", single_fox=False)
        self.assertTrue(
            validate_run_state(state({4: [rec(1, "a")]}, {"a": passing}), [4], 1)["valid"]
        )

        pending = validate_run_state(
            state({4: [rec(1, "a"), rec(2, "b")]}, {"a": retry, "b": retry}),
            [4],
            1,
        )
        self.assertTrue(pending["valid"])
        self.assertEqual(pending["scenes"][0]["status"], "PENDING")

        invalid_cases = [
            ({}, {}),
            ({4: [rec(1, "a")]}, {}),
            ({4: [rec(1, "a"), rec(1, "b")]}, {"a": retry, "b": retry}),
            ({4: [rec(1, "a"), rec(2, "b")]}, {"a": passing, "b": retry}),
            ({4: [rec(1, "a"), rec(2, "b")]}, {"a": retry}),
            ({4: [rec(1, "a"), rec(2, "b"), rec(3, "c")]}, {"a": retry, "b": retry, "c": retry}),
        ]
        for records, reviews in invalid_cases:
            self.assertFalse(validate_run_state(state(records, reviews), [4], 1)["valid"])

    def test_tool_guards_in_notebook(self) -> None:
        tools_cell = source("async def generate_batch")
        self.assertIn("prepare_initial_batch(", tools_cell)
        self.assertIn("prepare_retry_batch(", tools_cell)
        self.assertIn("result.output.scene_id != scene_id", source("async def judge_image"))
        self.assertIn("with GPU_JOB_LOCK:", source("def run_gpu_batch"))


class ReliabilityTests(unittest.TestCase):
    """Preemption, standalone worker policy, S3 hardening, and rollback verification."""

    def test_preemption_records(self) -> None:
        cases = [
            ("ERROR", "Preempted", True),
            ("FAILED", "Preempted", True),
            ("FAILED", "ContainerFailed", False),
            ("COMPLETED", "Preempted", False),
            ("UNKNOWN", "Preempted", False),
        ]
        for state_name, code, expected in cases:
            job = SimpleNamespace(
                status=state_name, record={"status": {"state_details": {"code": code}}}
            )
            self.assertEqual(is_preempted(job), expected)
        self.assertFalse(is_preempted(SimpleNamespace(status="ERROR", record=None)))

    def test_worker_standalone_and_cuda_policy(self) -> None:
        worker_path = ROOT / "job_gen_hw2.py"
        worker_text = worker_path.read_text(encoding="utf-8")
        tree = ast.parse(worker_text)
        imported_modules = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_modules.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_modules.add(node.module.split(".")[0])
        self.assertNotIn("ai_creator_lab", imported_modules)
        self.assertNotIn("hw2_storage", imported_modules)

        spec = importlib.util.spec_from_file_location("hw2_worker", worker_path)
        worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(worker)

        with patch.dict(os.environ, {}, clear=True):
            self.assertTrue(worker.prefer_no_cudnn_from_env())
        with patch.dict(os.environ, {worker.PREFER_NO_CUDNN_ENV: "false"}):
            self.assertFalse(worker.prefer_no_cudnn_from_env())
        with patch.dict(os.environ, {worker.PREFER_NO_CUDNN_ENV: "invalid"}):
            with self.assertRaises(ValueError):
                worker.prefer_no_cudnn_from_env()

        for passes, prefer_no, expected in [
            ({True: True, False: True}, True, False),
            ({True: True, False: True}, False, True),
            ({True: True, False: False}, True, True),
            ({True: False, False: True}, False, False),
        ]:
            fake = make_fake_torch(passes)
            self.assertEqual(worker.diagnose_cuda(fake, prefer_no_cudnn=prefer_no), expected)
            self.assertEqual(fake.backends.cudnn.enabled, expected)

        with self.assertRaises(RuntimeError):
            worker.diagnose_cuda(make_fake_torch({True: False, False: False}))

        unavailable = make_fake_torch({True: True, False: True})
        unavailable.cuda = SimpleNamespace(is_available=lambda: False)
        with self.assertRaises(RuntimeError):
            worker.diagnose_cuda(unavailable)

        self.assertLess(
            worker_text.index("    diagnose_cuda(torch)"),
            worker_text.index("    pipe = load_pipeline(spec)"),
        )

        valid_req = {
            "kind": "images",
            "prompts": ["a red fox"],
            "seeds": [7],
            "width": 512,
            "height": 512,
            "num_inference_steps": 20,
            "guidance_scale": 4.5,
            "negative_prompt": "",
            "out": "/data/jobs/test",
        }
        normalized = worker.validate_request(valid_req)
        self.assertEqual(normalized["guidance_scale"], 4.5)

        bad_requests = [
            "not-a-dict",
            {**valid_req, "kind": "videos"},
            {**valid_req, "prompts": []},
            {**valid_req, "prompts": ["  "]},
            {**valid_req, "prompts": ["ok", 123]},
            {**valid_req, "seeds": [True]},
            {**valid_req, "seeds": [7, 8]},
            {**valid_req, "width": True},
            {**valid_req, "height": 0},
            {**valid_req, "num_inference_steps": -5},
            {**valid_req, "guidance_scale": -0.1},
            {**valid_req, "guidance_scale": float("nan")},
            {**valid_req, "guidance_scale": float("inf")},
            {**valid_req, "negative_prompt": 123},
            {**valid_req, "out": " "},
        ]
        for bad_req in bad_requests:
            with self.subTest(bad_req=bad_req), self.assertRaises(ValueError):
                worker.validate_request(bad_req)

    def test_s3_dynamic_endpoint_timeout_and_redaction(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(hw2_storage.S3_ENDPOINT, hw2_storage.DEFAULT_S3_ENDPOINT)
        with self.assertRaises(AttributeError):
            _ = hw2_storage.DOES_NOT_EXIST
        with patch.dict(os.environ, {"S3_ENDPOINT_URL": "https://custom-s3.example"}):
            self.assertEqual(get_s3_endpoint(), "https://custom-s3.example")
            self.assertEqual(hw2_storage.S3_ENDPOINT, "https://custom-s3.example")

        redacted = redact_error_text(
            "fatal: s3://private-bucket-123/jobs/x access denied AKIAIOSFODNN7EXAMPLE "
            "aws_access_key_id=key123 aws_secret_access_key=supersecret Authorization: Bearer tok123"
        )
        self.assertNotIn("private-bucket-123", redacted)
        self.assertNotIn("AKIAIOSFODNN7EXAMPLE", redacted)
        self.assertNotIn("key123", redacted)
        self.assertNotIn("supersecret", redacted)
        self.assertNotIn("tok123", redacted)
        self.assertIn("s3://<redacted>", redacted)
        self.assertEqual(redact_error_text("abcdef", max_length=2), "ab")

        for bad_timeout in (0, -1, True, float("inf")):
            with self.assertRaises(ValueError):
                s3("ls", timeout=bad_timeout)

        with patch("ai_creator_lab.storage.subprocess.run") as mock_run:
            with patch.dict(os.environ, {"S3_ENDPOINT_URL": "https://fallback.example"}):
                s3("ls", endpoint_url="   ")
            self.assertIn("https://fallback.example", mock_run.call_args.args[0])

        with patch("ai_creator_lab.storage.subprocess.run") as mock_run:
            mock_run.side_effect = subprocess.TimeoutExpired(cmd="aws", timeout=5)
            with self.assertRaises(RuntimeError) as ctx:
                s3("ls", timeout=5, endpoint_url="https://endpoint.test")
            self.assertIn("timed out", str(ctx.exception))

        with patch("ai_creator_lab.storage.subprocess.run") as mock_run:
            mock_run.side_effect = subprocess.CalledProcessError(
                returncode=1,
                cmd="aws",
                stderr="error accessing s3://secret-bucket/key with AKIAIOSFODNN7EXAMPLE",
            )
            with self.assertRaises(RuntimeError) as ctx:
                s3("cp", "a", "b")
            self.assertNotIn("secret-bucket", str(ctx.exception))
            self.assertNotIn("AKIAIOSFODNN7EXAMPLE", str(ctx.exception))

    def test_download_validation_collisions_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            fixture = base / "fixture"
            fixture.mkdir()
            Image.new("RGB", (16, 16), "red").save(fixture / "image-0.png")
            good_png = (fixture / "image-0.png").read_bytes()
            self.assertTrue(good_png.endswith(PNG_IEND_TRAILER))
            metrics = {"width": 16, "height": 16, "seeds": [7], "latency_s": [1.0]}

            def execute(case: str, use_shim: bool = False) -> None:
                tag = f"{case}_{'shim' if use_shim else 'pkg'}"
                folder = base / tag
                folder.mkdir()
                out = folder / "jobs" / "job"
                images = folder / "images"
                (fixture / "image-0.png").write_bytes(good_png)
                (fixture / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

                if case == "corrupt":
                    (fixture / "image-0.png").write_bytes(b"bad")
                elif case == "missing_trailer":
                    (fixture / "image-0.png").write_bytes(good_png[:-4] + b"XXXX")
                elif case == "corrupt_idat":
                    idat_pos = good_png.index(b"IDAT")
                    chunk_len = int.from_bytes(good_png[idat_pos - 4 : idat_pos], "big")
                    bad_payload = b"\x78\x9c\xff\xff\x00\x00"
                    new_chunk = (
                        struct.pack(">I", len(bad_payload))
                        + b"IDAT"
                        + bad_payload
                        + struct.pack(">I", zlib.crc32(b"IDAT" + bad_payload) & 0xFFFFFFFF)
                    )
                    corrupted = (
                        good_png[: idat_pos - 4]
                        + new_chunk
                        + good_png[idat_pos + 4 + chunk_len + 4 :]
                    )
                    self.assertTrue(corrupted.endswith(PNG_IEND_TRAILER))
                    (fixture / "image-0.png").write_bytes(corrupted)
                elif case == "size":
                    Image.new("RGB", (2, 2)).save(fixture / "image-0.png")
                elif case == "json":
                    (fixture / "metrics.json").write_text("{", encoding="utf-8")
                elif case == "latency":
                    (fixture / "metrics.json").write_text(
                        json.dumps({**metrics, "latency_s": []}), encoding="utf-8"
                    )
                elif case == "bad_latency_bool":
                    (fixture / "metrics.json").write_text(
                        json.dumps({**metrics, "latency_s": [True]}), encoding="utf-8"
                    )
                elif case == "bad_latency_neg":
                    (fixture / "metrics.json").write_text(
                        json.dumps({**metrics, "latency_s": [-0.5]}), encoding="utf-8"
                    )
                elif case == "bad_latency_nan":
                    (fixture / "metrics.json").write_text(
                        json.dumps({**metrics, "latency_s": [float("nan")]}), encoding="utf-8"
                    )
                elif case == "bad_seeds":
                    (fixture / "metrics.json").write_text(
                        json.dumps({**metrics, "seeds": [999]}), encoding="utf-8"
                    )
                elif case == "bad_dims":
                    (fixture / "metrics.json").write_text(
                        json.dumps({**metrics, "width": 32}), encoding="utf-8"
                    )
                elif case == "job_dir_exists":
                    out.mkdir(parents=True)
                elif case == "dest_exists":
                    images.mkdir(parents=True)
                    (images / "scene-04-attempt-01.png").write_bytes(b"existing")

                def download(*args):
                    name = Path(args[-1]).name
                    if case == "missing" and name.endswith(".png"):
                        return
                    if case == "failure" and name == "metrics.json":
                        raise RuntimeError("network mock")
                    shutil.copyfile(fixture / name, args[-1])

                copy_side_effect = (
                    OSError("publish failure") if case in {"publish", "rollback_mask"} else None
                )
                copy_wraps = None if copy_side_effect else shutil.copyfileobj
                real_rmtree = shutil.rmtree

                def selective_rmtree(target, *args, **kwargs):
                    if Path(target) == out:
                        raise PermissionError("locked file")
                    return real_rmtree(target, *args, **kwargs)

                rmtree_target = "ai_creator_lab.storage.shutil.rmtree"
                rmtree_side_effect = selective_rmtree if case == "rollback_mask" else None

                items = [{"seed": 7, "scene_id": 4, "attempt": 1}]
                if case == "duplicate_items":
                    items = [
                        {"seed": 7, "scene_id": 4, "attempt": 1},
                        {"seed": 8, "scene_id": 4, "attempt": 1},
                    ]

                with (
                    patch("shutil.copyfileobj", side_effect=copy_side_effect, wraps=copy_wraps),
                    patch(rmtree_target, side_effect=rmtree_side_effect)
                    if rmtree_side_effect
                    else nullcontext(),
                ):
                    if case == "valid":
                        if use_shim:
                            with patch.object(hw2_storage, "s3", side_effect=download):
                                result = hw2_storage.download_verified_job(
                                    "bucket", "job", items, 16, 16, out, images
                                )
                        else:
                            result = download_verified_job(
                                "bucket", "job", items, 16, 16, out, images, s3_fn=download
                            )
                        self.assertEqual(result["seeds"], [7])
                        self.assertTrue((images / "scene-04-attempt-01.png").is_file())
                    elif case == "rollback_mask":
                        with (
                            self.assertLogs("ai_creator_lab.storage", level="WARNING") as logs,
                            self.assertRaises(OSError) as ctx,
                        ):
                            download_verified_job(
                                "bucket", "job", items, 16, 16, out, images, s3_fn=download
                            )
                        self.assertIn("publish failure", str(ctx.exception))
                        self.assertTrue(any("locked file" in entry for entry in logs.output))
                        self.assertFalse(any(images.glob("*.png")))
                    elif case in {"job_dir_exists", "dest_exists", "duplicate_items"}:
                        with self.assertRaises(FileExistsError):
                            download_verified_job(
                                "bucket", "job", items, 16, 16, out, images, s3_fn=download
                            )
                        if case == "dest_exists":
                            self.assertEqual(
                                (images / "scene-04-attempt-01.png").read_bytes(), b"existing"
                            )
                    else:
                        expected_exceptions = {
                            "missing": ValueError,
                            "corrupt": (ValueError, OSError, SyntaxError),
                            "missing_trailer": ValueError,
                            "corrupt_idat": (OSError, ValueError, zlib.error),
                            "size": ValueError,
                            "json": json.JSONDecodeError,
                            "latency": ValueError,
                            "bad_latency_bool": ValueError,
                            "bad_latency_neg": ValueError,
                            "bad_latency_nan": ValueError,
                            "bad_seeds": ValueError,
                            "bad_dims": ValueError,
                            "failure": RuntimeError,
                            "publish": OSError,
                        }[case]
                        if use_shim:
                            with (
                                patch.object(hw2_storage, "s3", side_effect=download),
                                self.assertRaises(expected_exceptions),
                            ):
                                hw2_storage.download_verified_job(
                                    "bucket", "job", items, 16, 16, out, images
                                )
                        else:
                            with self.assertRaises(expected_exceptions):
                                download_verified_job(
                                    "bucket", "job", items, 16, 16, out, images, s3_fn=download
                                )
                        self.assertFalse(out.exists())
                        self.assertFalse(any(images.glob("*.png")))
                        self.assertFalse(any((folder / "jobs").glob(".job-stage-*")))

            for case in (
                "valid",
                "missing",
                "corrupt",
                "missing_trailer",
                "corrupt_idat",
                "size",
                "json",
                "latency",
                "bad_latency_bool",
                "bad_latency_neg",
                "bad_latency_nan",
                "bad_seeds",
                "bad_dims",
                "failure",
                "publish",
                "rollback_mask",
                "job_dir_exists",
                "dest_exists",
                "duplicate_items",
            ):
                with self.subTest(case=case):
                    execute(case, use_shim=False)
            for case in ("valid", "corrupt", "publish"):
                with self.subTest(case=f"shim_{case}"):
                    execute(case, use_shim=True)

            # Explicit WSL /mnt guard check without modifying live filesystem
            with (
                patch("ai_creator_lab.storage.tempfile.gettempdir", return_value="/mnt/c/temp"),
                patch(
                    "ai_creator_lab.storage.Path.resolve", return_value=PurePosixPath("/mnt/c/temp")
                ),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    download_verified_job(
                        "bucket",
                        "job",
                        [{"seed": 7, "scene_id": 4, "attempt": 1}],
                        16,
                        16,
                        base / "wsl_jobs" / "job",
                        base / "wsl_images",
                        s3_fn=lambda *a: None,
                    )
                self.assertIn("/mnt", str(ctx.exception))

            for bad_args in (
                ("", "job", [{"seed": 7, "scene_id": 4, "attempt": 1}], 16, 16),
                ("bucket", "  ", [{"seed": 7, "scene_id": 4, "attempt": 1}], 16, 16),
                ("bucket", "job", [], 16, 16),
                ("bucket", "job", [{"seed": 7, "scene_id": 4, "attempt": 1}], True, 16),
            ):
                with self.assertRaises(ValueError):
                    download_verified_job(
                        *bad_args,
                        base / "bad_jobs" / "job",
                        base / "bad_images",
                        s3_fn=lambda *a: None,
                    )

            # Explicit direct validate_png_file sanity check
            validate_png_file(fixture / "image-0.png", 16, 16)

    def test_notebook_nbformat_when_available(self) -> None:
        try:
            import nbformat
        except ImportError:
            self.skipTest("nbformat is not installed")
        nbformat.validate(nbformat.read(NOTEBOOK, as_version=4))


if __name__ == "__main__":
    unittest.main(verbosity=2)
