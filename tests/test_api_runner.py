import pytest
from PIL import Image

from mmcqa_tr.api_runner import (
    API_BASE_URLS,
    build_chat_payload,
    encode_image_data_url,
    run_api_experiment,
)
from mmcqa_tr.checkpoint import load_checkpoint_jsonl
from mmcqa_tr.retriever import QuestionTemplateRetriever


@pytest.fixture
def media(tmp_path):
    root = tmp_path / "media"
    (root / "images").mkdir(parents=True)
    rows = []
    for i, q in enumerate(("Tabelada hangi kelime yazmaktadır?", "Görselde kaç kişi var?")):
        Image.new("RGB", (64, 32), color=(120, 80, 40)).save(root / "images" / f"r{i}.jpg")
        rows.append({"id": f"r{i}", "image": f"images/r{i}.jpg", "question": q, "answer": "2"})
    return root, rows


def test_encode_image_and_build_chat_payload(media):
    root, _ = media
    url = encode_image_data_url(root / "images" / "r0.jpg", max_side=32)
    assert url.startswith("data:image/jpeg;base64,")
    payload = build_chat_payload(url, ["Soru?", "Kısa cevap"], api_model="zai-org/GLM-5.3-Flash", max_new_tokens=32)
    assert payload["model"] == "zai-org/GLM-5.3-Flash"
    assert payload["max_tokens"] == 32 and payload["temperature"] == 0.0
    content = payload["messages"][0]["content"]
    assert content[0]["type"] == "image_url" and content[1]["text"] == "Soru?"


def test_run_api_experiment_routes_ocr_strips_think_and_resumes(media, tmp_path):
    root, rows = media
    train_rows = [
        {"id": "t1", "image": "images/t1.jpg", "question": "Kaç pencere var?", "answer": "3"},
        {"id": "t2", "image": "images/t2.jpg", "question": "Kaç ağaç var?", "answer": "5"},
    ]
    ret = QuestionTemplateRetriever(train_rows)
    seen = []

    def fake_request(url, key, payload):
        seen.append((url, key, payload))
        if len(seen) == 1:
            return "<think>okuyorum</think> Turkcell."
        return "2"

    out = tmp_path / "api_run.jsonl"
    s = run_api_experiment(
        rows, root, out,
        api_model="zai-org/GLM-5.3-Flash",
        base_url="openrouter",
        api_key="test-key",
        prompt_preset="vlmeval_dynamic_ocr_routed_tr",
        few_shot_retriever=ret,
        few_shot_k=2,
        request_fn=fake_request,
    )
    assert s["n_done"] == 2 and s["n_errors"] == 0
    assert seen[0][0] == API_BASE_URLS["openrouter"]
    recs, _ = load_checkpoint_jsonl(out)
    assert recs["r0"]["ocr_routed"] is True and recs["r0"]["exemplar_ids"] == []
    assert recs["r0"]["clean_answer"] == "Turkcell"
    assert recs["r1"]["ocr_routed"] is False and len(recs["r1"]["exemplar_ids"]) == 2
    assert recs["r1"]["clean_answer"] == "2"

    # Resume skips completed items without calling request_fn again
    s2 = run_api_experiment(
        rows, root, out,
        api_model="zai-org/GLM-5.3-Flash",
        base_url="openrouter",
        api_key="test-key",
        prompt_preset="vlmeval_dynamic_ocr_routed_tr",
        few_shot_retriever=ret,
        few_shot_k=2,
        request_fn=lambda *a: (_ for _ in ()).throw(AssertionError("should not call API on resume")),
    )
    assert s2["n_new"] == 0 and s2["n_done"] == 2

    # Config mismatch fails visibly
    with pytest.raises(ValueError, match="different API config"):
        run_api_experiment(
            rows, root, out,
            api_model="moonshotai/Kimi-K3.1-Pro",
            base_url="openrouter",
            api_key="test-key",
            prompt_preset="vlmeval_dynamic_ocr_routed_tr",
            few_shot_retriever=ret,
            few_shot_k=2,
            request_fn=fake_request,
        )
