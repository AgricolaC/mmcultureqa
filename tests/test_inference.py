import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
from PIL import Image

from mmcqa_tr import inference
from mmcqa_tr.checkpoint import load_checkpoint_jsonl
from mmcqa_tr.inference import (
    MODEL_PRESETS,
    ModelSpec,
    run_experiment,
    select_compute_dtype,
    visual_tokens_from_grid,
    visual_tokens_to_max_pixels,
)

HEAVY = ["torch", "transformers", "bitsandbytes", "bert_score", "qwen_omni_utils", "accelerate", "peft", "liger_kernel"]


# ----------------------------------------------------------------------------- lazy imports
def test_importing_every_module_pulls_no_ml_library(tmp_path):
    # Sentinel packages that fail loudly if anything imports them at module import time.
    for name in HEAVY:
        (tmp_path / name).mkdir()
        (tmp_path / name / "__init__.py").write_text(f"raise ImportError('{name} imported eagerly')\n")
    code = ("import sys, mmcqa_tr, mmcqa_tr.postprocess, mmcqa_tr.data, mmcqa_tr.prompts, "
            "mmcqa_tr.checkpoint, mmcqa_tr.eval_utils, mmcqa_tr.inference, mmcqa_tr.retriever, "
            "mmcqa_tr.mbr, mmcqa_tr.sft, mmcqa_tr.api_runner\n"
            f"print([m for m in {HEAVY!r} if m in sys.modules])")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={"PYTHONPATH": str(tmp_path), "PATH": ""}, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "[]"


# ----------------------------------------------------------------------------- pure helpers
def test_visual_tokens_to_max_pixels_differs_by_patch_size():
    assert visual_tokens_to_max_pixels(MODEL_PRESETS["qwen25_omni_3b"], 512) == 512 * 28 * 28 == 401_408
    assert visual_tokens_to_max_pixels(MODEL_PRESETS["qwen3_vl_8b"], 512) == 512 * 32 * 32 == 524_288


def test_visual_tokens_from_grid():
    assert visual_tokens_from_grid([[1, 36, 50]]) == 450
    assert visual_tokens_from_grid([[1, 36, 50]], merge_size=1) == 1800
    assert visual_tokens_from_grid([[1, 4, 4], [1, 2, 2]]) == 5


@pytest.mark.parametrize(("cc", "expected"), [(7, "float16"), (6, "float16"), (8, "bfloat16"), (9, "bfloat16"),
                                              (None, "float32")])
def test_select_compute_dtype(cc, expected):
    assert select_compute_dtype(cc) == expected


def test_select_compute_dtype_without_turing_guard_reproduces_official_bf16():
    assert select_compute_dtype(7, force_fp16_on_turing=False) == "bfloat16"


def test_model_presets():
    assert set(MODEL_PRESETS) == {
        "qwen25_omni_3b",
        "qwen3_vl_8b",
        "qwen3_vl_30b_a3b",
        "qwen3_vl_32b",
        "qwen35_9b",
        "qwen35_27b",
        "qwen35_35b_a3b",
        "qwen38_27b",
        "gemma4_31b",
        "gemma4_31b_qat",
        "gemma4_26b_a4b",
    }
    omni, vl, vl30, vl32, q9, q27, q35, q38, g31, g31q, g26 = (
        MODEL_PRESETS[k]
        for k in ("qwen25_omni_3b", "qwen3_vl_8b", "qwen3_vl_30b_a3b", "qwen3_vl_32b",
                  "qwen35_9b", "qwen35_27b", "qwen35_35b_a3b", "qwen38_27b",
                  "gemma4_31b", "gemma4_31b_qat", "gemma4_26b_a4b")
    )
    assert isinstance(omni, ModelSpec)
    assert (omni.model_id, omni.patch_px, omni.default_visual_tokens, omni.high_res_visual_tokens, omni.loader,
            omni.supports_thinking) == ("Qwen/Qwen2.5-Omni-3B", 28, 512, 1024, "qwen25_omni", False)
    assert (vl.model_id, vl.patch_px, vl.default_visual_tokens, vl.high_res_visual_tokens, vl.loader,
            vl.supports_thinking) == ("Qwen/Qwen3-VL-8B-Instruct", 32, 512, 1280, "auto_vlm", False)
    assert (vl30.model_id, vl30.high_res_visual_tokens, vl30.supports_thinking) == (
        "Qwen/Qwen3-VL-30B-A3B-Instruct", 1536, False)
    assert (vl32.model_id, vl32.high_res_visual_tokens, vl32.supports_thinking) == (
        "Qwen/Qwen3-VL-32B-Instruct", 1536, False)
    assert (q9.model_id, q9.patch_px, q9.loader, q9.supports_thinking) == ("Qwen/Qwen3.5-9B", 32, "auto_vlm", True)
    assert (q27.model_id, q27.high_res_visual_tokens, q27.supports_thinking) == ("Qwen/Qwen3.5-27B", 1536, True)
    assert (q35.model_id, q35.default_visual_tokens, q35.high_res_visual_tokens, q35.supports_thinking) == (
        "Qwen/Qwen3.5-35B-A3B", 768, 1536, True)
    assert (q38.model_id, q38.high_res_visual_tokens, q38.supports_thinking) == ("Qwen/Qwen3.8-27B", 1536, True)
    assert (g31.model_id, g31.high_res_visual_tokens, g31.supports_thinking) == ("google/gemma-4-31B-it", 1536, False)
    assert (g31q.model_id, g31q.high_res_visual_tokens, g31q.supports_thinking) == (
        "google/gemma-4-31B-it-qat-w4a16-ct", 1280, False)
    assert (g26.model_id, g26.high_res_visual_tokens, g26.supports_thinking) == ("google/gemma-4-26B-A4B-it", 1536, False)


# ----------------------------------------------------------------------------- run_experiment with a fake model
class FakeBackend:
    def __init__(self, replies=None, grid=((1, 20, 20),), delay=0.0, fail_ids=()):
        self.replies = replies or {}
        self.grid = [list(g) for g in grid]
        self.delay = delay
        self.fail_ids = set(fail_ids)
        self.calls = []
        self.merge_size = 2

    def generate(self, image, parts, *, enable_thinking, max_new_tokens):
        assert image.mode == "RGB"
        qid = parts[-2]
        self.calls.append((qid, enable_thinking, max_new_tokens))
        time.sleep(self.delay)
        if qid in self.fail_ids:
            raise RuntimeError("CUDA out of memory" if qid == "oom" else "boom")
        reply = self.replies.get((qid, enable_thinking), self.replies.get(qid, "tuğla."))
        return reply, self.grid

    def info(self):
        return {"torch": "fake", "transformers": "fake", "dtype": "float16", "compute_capability": [7, 5]}


@pytest.fixture
def media(tmp_path):
    root = tmp_path / "media"
    (root / "images").mkdir(parents=True)
    rows = []
    for i in range(6):
        Image.new("L", (32, 16)).save(root / "images" / f"r{i}.jpg")
        rows.append({"id": f"r{i}", "image": f"images/r{i}.jpg", "question": f"r{i}", "answer": "Tuğla"})
    return root, rows


def _use(monkeypatch, backend):
    loads = []

    def fake_load(spec, *, max_visual_tokens, quantize_4bit, skip_visual_4bit=True, adapter_path=None):
        loads.append((spec.model_id, max_visual_tokens, quantize_4bit, skip_visual_4bit, adapter_path))
        return backend

    monkeypatch.setattr(inference, "load_backend", fake_load)
    return loads


def test_run_experiment_writes_raw_and_clean_and_meta(media, tmp_path, monkeypatch):
    root, rows = media
    backend = FakeBackend()
    loads = _use(monkeypatch, backend)
    out = tmp_path / "runs" / "run0.jsonl"
    summary = run_experiment(rows, root, out, model_key="qwen25_omni_3b", prompt_preset="official_notebook",
                             max_visual_tokens=512, limit=4)
    assert loads == [("Qwen/Qwen2.5-Omni-3B", 512, True, True, None)]
    records, dropped = load_checkpoint_jsonl(out)
    assert dropped == 0 and sorted(records) == ["r0", "r1", "r2", "r3"]
    rec = records["r0"]
    assert rec["raw_answer"] == "tuğla." and rec["clean_answer"] == "Tuğla"
    assert rec["visual_tokens"] == 100 and rec["image_grid_thw"] == [[1, 20, 20]]
    assert rec["model_key"] == "qwen25_omni_3b" and rec["prompt_preset"] == "official_notebook"
    assert backend.calls[0] == ("r0", False, 32)
    meta = json.loads(out.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert meta["n_done"] == 4 and meta["n_errors"] == 0 and not meta["killed"]
    assert meta["backend"]["dtype"] == "float16"
    assert meta["max_visual_tokens_seen"] == 100
    assert summary["n_done"] == 4 and set(summary["records"]) == {"r0", "r1", "r2", "r3"}


def test_run_experiment_resumes_and_retries_failures(media, tmp_path, monkeypatch):
    root, rows = media
    out = tmp_path / "run.jsonl"
    _use(monkeypatch, FakeBackend(fail_ids={"r2"}))
    first = run_experiment(rows, root, out, model_key="qwen25_omni_3b", prompt_preset="concise_tr",
                           max_visual_tokens=512)
    assert first["n_errors"] == 1
    assert load_checkpoint_jsonl(out)[0]["r2"]["error"].startswith("RuntimeError")
    backend = FakeBackend()
    _use(monkeypatch, backend)
    second = run_experiment(rows, root, out, model_key="qwen25_omni_3b", prompt_preset="concise_tr",
                            max_visual_tokens=512)
    assert [c[0] for c in backend.calls] == ["r2"]
    assert second["n_new"] == 1 and second["n_errors"] == 0
    assert load_checkpoint_jsonl(out)[0]["r2"]["clean_answer"] == "Tuğla"


def test_run_experiment_skips_model_load_when_complete(media, tmp_path, monkeypatch):
    root, rows = media
    out = tmp_path / "run.jsonl"
    _use(monkeypatch, FakeBackend())
    run_experiment(rows, root, out, model_key="qwen25_omni_3b", prompt_preset="concise_tr", max_visual_tokens=512)
    loads = _use(monkeypatch, FakeBackend())
    summary = run_experiment(rows, root, out, model_key="qwen25_omni_3b", prompt_preset="concise_tr",
                             max_visual_tokens=512)
    assert loads == [] and summary["n_new"] == 0 and summary["n_done"] == 6


def test_run_experiment_refuses_to_mix_configs_in_one_checkpoint(media, tmp_path, monkeypatch):
    root, rows = media
    out = tmp_path / "run.jsonl"
    _use(monkeypatch, FakeBackend())
    run_experiment(rows, root, out, model_key="qwen25_omni_3b", prompt_preset="concise_tr", max_visual_tokens=512,
                   limit=2)
    with pytest.raises(ValueError, match="different config"):
        run_experiment(rows, root, out, model_key="qwen25_omni_3b", prompt_preset="concise_tr",
                       max_visual_tokens=1024)


def test_run_experiment_think_fallback(media, tmp_path, monkeypatch):
    root, rows = media
    backend = FakeBackend(replies={
        ("r0", True): "<think>uzun uzun düşünüyorum ve",   # truncated: no </think>
        ("r0", False): "ahşap",
        ("r1", True): "düşündüm</think>\n\n2.",
    })
    _use(monkeypatch, backend)
    out = tmp_path / "think.jsonl"
    summary = run_experiment(rows, root, out, model_key="qwen35_9b", prompt_preset="concise_tr",
                             max_visual_tokens=512, enable_thinking=True, max_new_tokens=256, limit=2)
    records = load_checkpoint_jsonl(out)[0]
    assert records["r0"]["truncated_think"] and records["r0"]["think_fallback"]
    assert records["r0"]["clean_answer"] == "Ahşap"
    assert ("r0", False, inference.FALLBACK_MAX_NEW_TOKENS) in backend.calls
    assert records["r1"]["raw_answer"] == "2." and records["r1"]["clean_answer"] == "2"
    assert not records["r1"]["think_fallback"]
    assert summary["n_think_fallback"] == 1


def test_run_experiment_rejects_thinking_on_non_reasoning_model(media, tmp_path, monkeypatch):
    root, rows = media
    _use(monkeypatch, FakeBackend())
    with pytest.raises(ValueError, match="thinking"):
        run_experiment(rows, root, tmp_path / "x.jsonl", model_key="qwen3_vl_8b", prompt_preset="concise_tr",
                       max_visual_tokens=512, enable_thinking=True)


def test_run_experiment_kill_criterion_aborts_slow_smoke_run(media, tmp_path, monkeypatch):
    root, rows = media
    _use(monkeypatch, FakeBackend(delay=0.05))
    out = tmp_path / "slow.jsonl"
    summary = run_experiment(rows, root, out, model_key="qwen35_9b", prompt_preset="concise_tr",
                             max_visual_tokens=512, kill_sec_per_item=0.01)
    assert summary["killed"]
    assert "s/item" in summary["diagnostic"]
    assert summary["n_done"] < len(rows)


def test_run_experiment_kill_criterion_on_oom(media, tmp_path, monkeypatch):
    root, rows = media
    rows[0]["question"] = "oom"
    _use(monkeypatch, FakeBackend(fail_ids={"oom"}))
    summary = run_experiment(rows, root, tmp_path / "oom.jsonl", model_key="qwen35_9b", prompt_preset="concise_tr",
                             max_visual_tokens=512, kill_sec_per_item=15.0)
    assert summary["killed"] and "out of memory" in summary["diagnostic"]


def test_run_experiment_raises_when_visual_token_cap_not_applied(media, tmp_path, monkeypatch):
    root, rows = media
    _use(monkeypatch, FakeBackend(grid=((1, 64, 64),)))  # 1024 merged tokens > 512 cap
    out = tmp_path / "cap.jsonl"
    with pytest.raises(RuntimeError, match="visual-token cap"):
        run_experiment(rows, root, out, model_key="qwen3_vl_8b", prompt_preset="concise_tr", max_visual_tokens=512)
    assert load_checkpoint_jsonl(out)[0] == {}


def test_run_experiment_fewshot_preset_passes_exemplars(media, tmp_path, monkeypatch):
    root, rows = media
    seen = []

    class Recording(FakeBackend):
        def generate(self, image, parts, **kw):
            seen.append(parts)
            return super().generate(image, parts, **kw)

    _use(monkeypatch, Recording())
    shots = [{"id": "t", "question": "Kaç?", "answer": "2"}]
    run_experiment(rows, root, tmp_path / "fs.jsonl", model_key="qwen3_vl_8b", prompt_preset="concise_tr_fewshot",
                   max_visual_tokens=1280, few_shot=shots, limit=1)
    assert seen[0][0].startswith("Örnek") and "Soru: Kaç?\nCevap: 2" in seen[0][0]


def test_run_experiment_refuses_max_new_tokens_and_few_shot_mismatch(media, tmp_path, monkeypatch):
    root, rows = media
    out = tmp_path / "cfg.jsonl"
    _use(monkeypatch, FakeBackend())
    shots_a = [{"id": "t1", "question": "Kaç?", "answer": "2"}]
    shots_b = [{"id": "t2", "question": "Ne?", "answer": "Tuğla"}]
    run_experiment(rows, root, out, model_key="qwen3_vl_8b", prompt_preset="concise_tr_fewshot",
                   max_visual_tokens=1280, max_new_tokens=32, few_shot=shots_a, limit=1)
    with pytest.raises(ValueError, match="different config"):
        run_experiment(rows, root, out, model_key="qwen3_vl_8b", prompt_preset="concise_tr_fewshot",
                       max_visual_tokens=1280, max_new_tokens=64, few_shot=shots_a, limit=2)
    with pytest.raises(ValueError, match="different config"):
        run_experiment(rows, root, out, model_key="qwen3_vl_8b", prompt_preset="concise_tr_fewshot",
                       max_visual_tokens=1280, max_new_tokens=32, few_shot=shots_b, limit=2)


def test_run_experiment_bounded_retries_settle_persistent_failures(media, tmp_path, monkeypatch):
    root, rows = media
    out = tmp_path / "retry.jsonl"
    b1 = FakeBackend(fail_ids={"r1"})
    _use(monkeypatch, b1)
    s1 = run_experiment(rows, root, out, model_key="qwen25_omni_3b", prompt_preset="concise_tr",
                        max_visual_tokens=512, max_retries=2, limit=3)
    assert s1["n_done"] == 2 and s1["n_settled"] == 2 and s1["n_errors"] == 1
    b2 = FakeBackend(fail_ids={"r1"})
    _use(monkeypatch, b2)
    s2 = run_experiment(rows, root, out, model_key="qwen25_omni_3b", prompt_preset="concise_tr",
                        max_visual_tokens=512, max_retries=2, limit=3)
    assert [c[0] for c in b2.calls] == ["r1"]
    assert s2["n_done"] == 2 and s2["n_settled"] == 3 and s2["n_errors"] == 1
    # Third run must not retry r1 again (prevents infinite export block; impl-review A2).
    b3 = FakeBackend(fail_ids={"r1"})
    loads = _use(monkeypatch, b3)
    s3 = run_experiment(rows, root, out, model_key="qwen25_omni_3b", prompt_preset="concise_tr",
                        max_visual_tokens=512, max_retries=2, limit=3)
    assert loads == [] and s3["n_new"] == 0 and s3["n_settled"] == 3


def test_is_degenerate_answer_and_rate_tracking(media, tmp_path, monkeypatch):
    assert inference.is_degenerate_answer("")
    assert inference.is_degenerate_answer("!!!!")
    assert inference.is_degenerate_answer("...")
    assert not inference.is_degenerate_answer("2")
    assert not inference.is_degenerate_answer("Tuğla")
    root, rows = media
    _use(monkeypatch, FakeBackend(replies={"r0": "!!!!", "r1": "Tuğla"}))
    s = run_experiment(rows, root, tmp_path / "deg.jsonl", model_key="qwen25_omni_3b",
                       prompt_preset="concise_tr", max_visual_tokens=512, limit=2)
    assert s["n_degenerate"] == 1 and s["degenerate_rate"] == 0.5


def test_run_experiment_dynamic_fewshot_retriever_logs_exemplars_and_guards_config(media, tmp_path, monkeypatch):
    from mmcqa_tr.retriever import QuestionTemplateRetriever

    root, rows = media
    train_rows = [
        {"id": "t1", "image": "images/t1.jpg", "question": "r0", "answer": "Tuğla"},
        {"id": "t2", "image": "images/t2.jpg", "question": "r1", "answer": "Ahşap"},
        {"id": "t3", "image": "images/t3.jpg", "question": "Kaç adet var?", "answer": "2"},
    ]
    ret = QuestionTemplateRetriever(train_rows)
    seen = []

    class Recording(FakeBackend):
        def generate(self, image, parts, **kw):
            seen.append(parts)
            return super().generate(image, parts, **kw)

    _use(monkeypatch, Recording())
    out = tmp_path / "dyn.jsonl"
    s = run_experiment(rows, root, out, model_key="qwen3_vl_8b", prompt_preset="dynamic_fewshot_tr",
                       max_visual_tokens=1280, few_shot_retriever=ret, few_shot_k=2, limit=1)
    assert seen[0][0].startswith("Örnek")
    assert s["retriever_id"] == f"{ret.fingerprint}:k=2"
    rec = load_checkpoint_jsonl(out)[0]["r0"]
    assert len(rec["exemplar_ids"]) == 2
    with pytest.raises(ValueError, match="different config"):
        run_experiment(rows, root, out, model_key="qwen3_vl_8b", prompt_preset="dynamic_fewshot_tr",
                       max_visual_tokens=1280, few_shot_retriever=ret, few_shot_k=3, limit=2)
    with pytest.raises(ValueError, match="not both"):
        run_experiment(rows, root, tmp_path / "bad.jsonl", model_key="qwen3_vl_8b", prompt_preset="dynamic_fewshot_tr",
                       max_visual_tokens=1280, few_shot=train_rows[:1], few_shot_retriever=ret, limit=1)


def test_run_experiment_guards_skip_visual_4bit_and_legacy_checkpoints(media, tmp_path, monkeypatch):
    root, rows = media
    out = tmp_path / "vis.jsonl"
    _use(monkeypatch, FakeBackend())
    run_experiment(rows, root, out, model_key="qwen3_vl_8b", prompt_preset="concise_tr",
                   max_visual_tokens=1280, skip_visual_4bit=False, limit=1)
    with pytest.raises(ValueError, match="different config"):
        run_experiment(rows, root, out, model_key="qwen3_vl_8b", prompt_preset="concise_tr",
                       max_visual_tokens=1280, skip_visual_4bit=True, limit=2)
    # Strip skip_visual_4bit to simulate a pre-fix checkpoint; resuming with True must still fail visibly.
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    for rec in lines:
        rec.pop("skip_visual_4bit", None)
    out.write_text("\n".join(json.dumps(r) for r in lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="different config"):
        run_experiment(rows, root, out, model_key="qwen3_vl_8b", prompt_preset="concise_tr",
                       max_visual_tokens=1280, skip_visual_4bit=True, limit=2)
    # Explicit skip_visual_4bit=False matches the legacy checkpoint and resumes cleanly.
    s = run_experiment(rows, root, out, model_key="qwen3_vl_8b", prompt_preset="concise_tr",
                       max_visual_tokens=1280, skip_visual_4bit=False, limit=2)
    assert s["n_done"] == 2 and s["n_new"] == 1


def test_load_backend_skips_visual_modules_and_sets_use_fast(monkeypatch):
    import types

    seen = {"bnb": [], "proc": [], "model": []}

    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        get_device_capability=lambda idx: (7, 5),
        get_device_name=lambda idx: "Tesla T4",
        is_bf16_supported=lambda: True,
        empty_cache=lambda: None,
    )
    fake_torch = types.SimpleNamespace(cuda=fake_cuda, float16="fp16", bfloat16="bf16", float32="fp32")

    class FakeModel:
        def eval(self):
            return self

    class FakeProc:
        def __init__(self):
            self.image_processor = types.SimpleNamespace(merge_size=2, size={"shortest_edge": 65536},
                                                         max_pixels=0, min_pixels=0)

    def fake_bnb(**kw):
        seen["bnb"].append(kw)
        return kw

    def fake_from_pretrained(cls_name):
        def _fn(model_id, **kw):
            seen["model" if "Model" in cls_name or "Thinker" in cls_name else "proc"].append((cls_name, model_id, kw))
            return FakeModel() if "Model" in cls_name or "Thinker" in cls_name else FakeProc()
        return _fn

    fake_tf = types.SimpleNamespace(
        __version__="4.57.6",
        BitsAndBytesConfig=fake_bnb,
        Qwen2_5OmniThinkerForConditionalGeneration=types.SimpleNamespace(
            from_pretrained=fake_from_pretrained("Qwen2_5OmniThinker")),
        AutoModelForImageTextToText=types.SimpleNamespace(from_pretrained=fake_from_pretrained("AutoModel")),
        Qwen2_5OmniProcessor=types.SimpleNamespace(from_pretrained=fake_from_pretrained("Qwen2_5OmniProcessor")),
        AutoProcessor=types.SimpleNamespace(from_pretrained=fake_from_pretrained("AutoProcessor")),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    inference._MODEL_CACHE.clear()
    try:
        b1 = inference.load_backend(MODEL_PRESETS["qwen3_vl_8b"], max_visual_tokens=1280,
                                    quantize_4bit=True, skip_visual_4bit=True)
        assert seen["bnb"][-1]["llm_int8_skip_modules"] == ["visual", "vision_tower", "lm_head"]
        assert seen["proc"][-1][2]["use_fast"] is True
        assert b1.info()["skip_visual_4bit"] is True

        b2 = inference.load_backend(MODEL_PRESETS["qwen25_omni_3b"], max_visual_tokens=512,
                                    quantize_4bit=True, skip_visual_4bit=False)
        assert "llm_int8_skip_modules" not in seen["bnb"][-1]
        assert seen["proc"][-1][2]["use_fast"] is True
        assert b2.info()["skip_visual_4bit"] is False
    finally:
        inference._MODEL_CACHE.clear()


def test_configure_image_processor_cap_handles_dict_and_sizedict():
    import dataclasses
    import types

    @dataclasses.dataclass
    class FakeSizeDict:
        height: int | None = None
        width: int | None = None
        longest_edge: int | None = None
        shortest_edge: int | None = None
        min_pixels: int | None = None
        max_pixels: int | None = None

    cap = 1280 * 32 * 32

    # transformers 5.x SizeDict (longest_edge/shortest_edge, no ip.max_pixels attribute)
    p5 = types.SimpleNamespace(image_processor=types.SimpleNamespace(
        size=FakeSizeDict(longest_edge=16_777_216, shortest_edge=65536),
    ))
    inference.configure_image_processor_cap(p5, cap)
    assert isinstance(p5.image_processor.size, FakeSizeDict)
    assert p5.image_processor.size.longest_edge == cap
    assert p5.image_processor.size.shortest_edge == 65536

    # transformers 5.x SizeDict using max_pixels/min_pixels fields
    p5_mp = types.SimpleNamespace(image_processor=types.SimpleNamespace(
        size=FakeSizeDict(max_pixels=16_777_216, min_pixels=65536),
    ))
    inference.configure_image_processor_cap(p5_mp, cap)
    assert p5_mp.image_processor.size.max_pixels == cap
    assert p5_mp.image_processor.size.min_pixels == 65536

    # transformers 4.x dict + top-level max_pixels/min_pixels
    p4 = types.SimpleNamespace(image_processor=types.SimpleNamespace(
        size={"longest_edge": 16_777_216, "shortest_edge": 65536},
        max_pixels=16_777_216,
        min_pixels=65536,
    ))
    inference.configure_image_processor_cap(p4, cap)
    assert p4.image_processor.size == {"longest_edge": cap, "shortest_edge": 65536}
    assert p4.image_processor.max_pixels == cap
    assert p4.image_processor.min_pixels == 65536


def test_run_experiment_ocr_routed_skips_exemplars_only_for_ocr_questions(media, tmp_path, monkeypatch):
    from mmcqa_tr.retriever import QuestionTemplateRetriever

    root, rows = media
    rows[0]["question"] = "Tabelada hangi kelime yazmaktadır?"
    rows[1]["question"] = "Görselde kaç kişi var?"
    train_rows = [
        {"id": "t1", "image": "images/t1.jpg", "question": "Kaç pencere var?", "answer": "2"},
        {"id": "t2", "image": "images/t2.jpg", "question": "Kaç ağaç var?", "answer": "4"},
        {"id": "t3", "image": "images/t3.jpg", "question": "Tabelada ne yazıyor?", "answer": "TURKCELL"},
    ]
    ret = QuestionTemplateRetriever(train_rows)
    seen_parts = []

    class Recording(FakeBackend):
        def generate(self, image, parts, **kw):
            seen_parts.append(parts)
            return "Turkcell" if "kelime" in parts[-2] else "2", self.grid

    _use(monkeypatch, Recording())
    out = tmp_path / "ocr_routed.jsonl"
    run_experiment(rows, root, out, model_key="qwen3_vl_8b", prompt_preset="vlmeval_dynamic_ocr_routed_tr",
                   max_visual_tokens=1280, few_shot_retriever=ret, few_shot_k=2, limit=2)
    recs, _ = load_checkpoint_jsonl(out)
    assert recs["r0"]["ocr_routed"] is True and recs["r0"]["exemplar_ids"] == []
    assert len(seen_parts[0]) == 2 and "bir ila üç kelime" in seen_parts[0][1]
    assert recs["r1"]["ocr_routed"] is False and len(recs["r1"]["exemplar_ids"]) == 2
    assert len(seen_parts[1]) == 3 and "single word or short phrase" in seen_parts[1][2]


def test_run_experiment_guards_adapter_path_and_legacy_none(media, tmp_path, monkeypatch):
    root, rows = media
    adp_a = tmp_path / "adp_a"
    adp_b = tmp_path / "adp_b"
    out = tmp_path / "adp.jsonl"
    loads = _use(monkeypatch, FakeBackend())
    run_experiment(rows, root, out, model_key="qwen3_vl_8b", prompt_preset="vlmeval_en_tr",
                   max_visual_tokens=1280, adapter_path=adp_a, limit=1)
    assert loads[-1][4] == str(adp_a.resolve())
    with pytest.raises(ValueError, match="different config"):
        run_experiment(rows, root, out, model_key="qwen3_vl_8b", prompt_preset="vlmeval_en_tr",
                       max_visual_tokens=1280, adapter_path=adp_b, limit=2)
    with pytest.raises(ValueError, match="different config"):
        run_experiment(rows, root, out, model_key="qwen3_vl_8b", prompt_preset="vlmeval_en_tr",
                       max_visual_tokens=1280, adapter_path=None, limit=2)


def test_gpu_sprint_profile_adapts_across_t4_l4_a100_g4():
    t4 = inference.gpu_sprint_profile(15.0, (7, 5))
    assert t4["tier"] == "t4_16gb" and t4["dtype"] == "float16" and t4["stage1_models"] == []

    l4 = inference.gpu_sprint_profile(22.5, (8, 9))
    assert l4["tier"] == "l4_24gb" and l4["dtype"] == "bfloat16"
    assert l4["stage1_models"] == [] and l4["high_res_vt"] == 1280

    a100 = inference.gpu_sprint_profile(40.0, (8, 0))
    assert a100["tier"] == "a100_40gb" and a100["stage1_models"] == ["qwen3_vl_30b_a3b", "qwen3_vl_32b"]

    g4 = inference.gpu_sprint_profile(95.0, (12, 0))
    assert g4["tier"] == "large_gpu_80gb_plus" and g4["dtype"] == "bfloat16" and g4["high_res_vt"] == 1536


def test_run_experiment_batched_oom_fallback_and_batch_size_resume(media, tmp_path, monkeypatch):
    root, rows = media
    out = tmp_path / "batched.jsonl"

    class BatchBackend(FakeBackend):
        def __init__(self, fail_first_batch=False):
            super().__init__()
            self.fail_first_batch = fail_first_batch
            self.batch_calls = 0

        def generate_batch(self, images, parts_list, *, enable_thinking, max_new_tokens):
            self.batch_calls += 1
            if self.fail_first_batch and self.batch_calls == 1:
                raise RuntimeError("CUDA out of memory")
            return [self.generate(img, parts, enable_thinking=enable_thinking, max_new_tokens=max_new_tokens)
                    for img, parts in zip(images, parts_list)]

    # Start with bs=1 for first 2 items, then resume at bs=2 with an OOM on first batch (ADR 0002 Q5=A).
    _use(monkeypatch, BatchBackend())
    s1 = run_experiment(rows, root, out, model_key="qwen3_vl_8b", prompt_preset="concise_tr",
                        max_visual_tokens=1280, limit=2, batch_size=1)
    assert s1["n_done"] == 2

    b2 = BatchBackend(fail_first_batch=True)
    _use(monkeypatch, b2)
    s2 = run_experiment(rows, root, out, model_key="qwen3_vl_8b", prompt_preset="concise_tr",
                        max_visual_tokens=1280, limit=6, batch_size=2)
    assert s2["n_done"] == 6 and s2["n_errors"] == 0
    assert s2["n_batch_oom_fallbacks"] == 1 and b2.batch_calls == 2
    recs, _ = load_checkpoint_jsonl(out)
    assert recs["r0"]["batch_size"] == 1
    assert recs["r2"]["batch_size"] == 1  # fell back to bs=1 on OOM
    assert recs["r4"]["batch_size"] == 2  # succeeded in batched mode
