import pytest

from mmcqa_tr.sft import (
    DEFAULT_LORA_MODULES,
    MOE_ATTN_LORA_MODULES,
    SftConfig,
    build_sft_messages,
    compute_checkpoint_schedule,
    mask_prompt_labels,
    recommended_sft_config,
    rslora_alpha,
    validate_no_split_leakage,
)


def test_rslora_alpha_scales_with_sqrt_rank():
    assert rslora_alpha(8) == 6
    assert rslora_alpha(16) == 8
    assert rslora_alpha(32) == 11
    assert rslora_alpha(64) == 16
    assert rslora_alpha(16, target_scale=4.0) == 16
    with pytest.raises(ValueError):
        rslora_alpha(0)
    with pytest.raises(ValueError):
        rslora_alpha(16, target_scale=0.0)


def test_recommended_sft_config_adapts_to_gpu_vram_and_moe():
    defaults = SftConfig()
    assert defaults.use_rslora is True and defaults.lora_r == 16 and defaults.lora_alpha == 8

    c80 = recommended_sft_config("qwen3_vl_8b", 80.0)
    assert c80.quantize_4bit is False and c80.max_visual_tokens == 1280
    assert c80.target_modules == DEFAULT_LORA_MODULES
    assert c80.use_rslora is True and c80.lora_alpha == 8

    c40 = recommended_sft_config("qwen3_vl_8b", 40.0, lora_r=32)
    assert c40.quantize_4bit is True and c40.max_visual_tokens == 1024
    assert c40.lora_r == 32 and c40.lora_alpha == 11

    c_hot = recommended_sft_config("qwen3_vl_8b", 40.0, lora_r=16, rslora_scale=4.0)
    assert c_hot.lora_alpha == 16

    c_std = recommended_sft_config("qwen3_vl_8b", 40.0, lora_r=32, use_rslora=False)
    assert c_std.use_rslora is False and c_std.lora_alpha == 64

    c_override = recommended_sft_config("qwen3_vl_8b", 40.0, lora_r=32, lora_alpha=24)
    assert c_override.lora_alpha == 24

    c32 = recommended_sft_config("qwen3_vl_32b", 80.0)
    assert c32.quantize_4bit is True and c32.learning_rate == 5e-5

    cmoe = recommended_sft_config("qwen3_vl_30b_a3b", 40.0)
    assert cmoe.target_modules == MOE_ATTN_LORA_MODULES


def test_validate_no_split_leakage_catches_id_and_image_overlap():
    tr = [{"id": "t1", "image": "images/a.jpg"}, {"id": "t2", "image": "images/b.jpg"}]
    ev_ok = [{"id": "d1", "image": "images/c.jpg"}]
    validate_no_split_leakage(tr, ev_ok)

    with pytest.raises(ValueError, match="id leakage"):
        validate_no_split_leakage(tr, [{"id": "t1", "image": "images/z.jpg"}])
    with pytest.raises(ValueError, match="image leakage"):
        validate_no_split_leakage(tr, [{"id": "d2", "image": "images/b.jpg"}])


def test_build_sft_messages_and_rejects_few_shot_preset():
    prompt_m, full_m = build_sft_messages("Kaç minare var?", " 2 ", preset="vlmeval_en_tr")
    assert len(prompt_m) == 1 and prompt_m[0]["role"] == "user"
    assert len(full_m) == 2 and full_m[1] == {"role": "assistant", "content": [{"type": "text", "text": "2"}]}
    with pytest.raises(ValueError, match="zero-shot"):
        build_sft_messages("Kaç?", "2", preset="dynamic_fewshot_tr")


def test_mask_prompt_labels_exact_and_1tok_bpe_boundary():
    # Exact prefix match
    labels = mask_prompt_labels([10, 20, 30, 40, 50], [10, 20, 30])
    assert labels == [-100, -100, -100, 40, 50]
    # 1-token boundary merge tolerance (last prompt token merged with first answer token)
    labels_bpe = mask_prompt_labels([10, 20, 99, 50], [10, 20, 30])
    assert labels_bpe == [-100, -100, 99, 50]
    # Pad tokens masked too
    labels_pad = mask_prompt_labels([10, 20, 40, 0], [10, 20], pad_token_id=0)
    assert labels_pad == [-100, -100, 40, -100]
    # Larger prefix mismatch raises loudly
    with pytest.raises(ValueError, match="prefix mismatch"):
        mask_prompt_labels([10, 99, 98, 40, 50], [10, 20, 30])
    # All masked raises loudly
    with pytest.raises(ValueError, match="zero supervised"):
        mask_prompt_labels([10, 20, 0], [10, 20], pad_token_id=0)


def test_compute_checkpoint_schedule_half_epochs():
    sched = compute_checkpoint_schedule(n_examples=9868, epochs=2.0, save_every_epochs=0.5, grad_accum_steps=16)
    tags = [t for _, t in sched]
    steps = [s for s, _ in sched]
    assert tags == ["epoch_0.5", "epoch_1", "epoch_1.5", "epoch_2"]
    assert steps == sorted(steps) and steps[-1] == 1234


def test_find_resume_checkpoint_picks_latest_saved_adapter(tmp_path):
    from mmcqa_tr.sft import find_resume_checkpoint

    sched = [(308, "epoch_0.5"), (617, "epoch_1"), (925, "epoch_1.5"), (1234, "epoch_2")]
    assert find_resume_checkpoint(tmp_path, sched) is None
    (tmp_path / "epoch_0.5").mkdir()
    (tmp_path / "epoch_0.5" / "adapter_config.json").write_text("{}")
    assert find_resume_checkpoint(tmp_path, sched) == (308, "epoch_0.5", tmp_path / "epoch_0.5")
    (tmp_path / "epoch_1").mkdir()
    (tmp_path / "epoch_1" / "adapter_config.json").write_text("{}")
    assert find_resume_checkpoint(tmp_path, sched) == (617, "epoch_1", tmp_path / "epoch_1")


def test_mask_labels_from_response_marker_uses_last_occurrence_and_falls_back():
    from mmcqa_tr.sft import mask_labels_from_response_marker

    # Marker [90, 91] appears twice (once in prompt text, once before assistant answer) -> uses last!
    full = [1, 90, 91, 2, 3, 90, 91, 40, 50, 0]
    assert mask_labels_from_response_marker(full, [90, 91], pad_token_id=0) == [
        -100, -100, -100, -100, -100, -100, -100, 40, 50, -100
    ]
    # Missing marker -> returns None so caller falls back to two-pass masking
    assert mask_labels_from_response_marker([1, 2, 3, 4], [90, 91]) is None
    # Nothing after marker -> returns None
    assert mask_labels_from_response_marker([1, 2, 90, 91], [90, 91]) is None
    assert mask_labels_from_response_marker([1, 2, 90, 91, 0], [90, 91], pad_token_id=0) is None


def test_incremental_sft_metrics_append_resume_filter_and_meta(tmp_path):
    import json
    from mmcqa_tr.sft import append_sft_metric, load_sft_metrics, rewrite_sft_metrics, write_sft_meta

    assert load_sft_metrics(tmp_path) == []

    append_sft_metric(tmp_path, {"step": 25, "loss": 1.5, "lr": 1e-4})
    append_sft_metric(tmp_path, {"step": 50, "loss": 1.2, "lr": 9e-5, "checkpoint": "epoch_0.5"})
    append_sft_metric(tmp_path, {"step": 75, "loss": 1.1, "lr": 8e-5})

    # Simulate a truncated trailing line from a Colab disconnect mid-write
    metrics_path = tmp_path / "sft_metrics.jsonl"
    metrics_path.write_text(metrics_path.read_text(encoding="utf-8") + '{"step": 100, "loss":', encoding="utf-8")

    all_valid = load_sft_metrics(tmp_path)
    assert [e["step"] for e in all_valid] == [25, 50, 75]

    resumed = load_sft_metrics(tmp_path, max_step=50)
    assert [e["step"] for e in resumed] == [25, 50]

    rewrite_sft_metrics(tmp_path, resumed)
    assert [e["step"] for e in load_sft_metrics(tmp_path)] == [25, 50]

    meta_path = write_sft_meta(tmp_path, {"status": "running", "loss_history": resumed})
    assert json.loads(meta_path.read_text(encoding="utf-8")) == {"status": "running", "loss_history": resumed}
