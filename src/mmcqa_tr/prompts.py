"""Prompt presets for the ``qa_turkey_tr`` ablation ladder.

A prompt is an ordered list of text parts that follow the image in the user turn,
mirroring the official notebook: ``[image, question, instruction]``. Run 0 uses the
organizer wording verbatim (``baselines/baseline_qa_colab.ipynb`` cell 10, whose
``LANGUAGE`` map has no ``tr`` and falls back to "the question's language").
"""

from __future__ import annotations

# Qwen2.5-Omni expects its own system identity (official notebook cell 10).
OMNI_SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
               "perceiving auditory and visual inputs, as well as generating text and speech.")

_OFFICIAL = ("Answer the question about the image in one or two sentences, in {language}. "
             "Give only the answer.")

_CONCISE_TR = ("Soruyu görsele bakarak yalnızca kısa cevapla yanıtla: bir ila üç kelime ya da "
               "rakamla yazılmış tek bir sayı. Tam cümle kurma, açıklama ekleme ve sonuna nokta koyma. "
               "Cevabı Türkçe ver, ilk harfini büyük yaz; görseldeki yazıları aynen, büyük/küçük harfiyle "
               "yaz. Yalnızca cevabı ver.")

# Qwen-VL / VLMEvalKit / lmms-eval native short-answer golden prompt adapted for Turkish + verbatim OCR.
_VLMEVAL_EN_TR = (
    "Answer the question in Turkish using a single word or short phrase "
    "(if the question asks for text written in the image, copy it verbatim in its original language and casing)."
)

# Zero hardcoded examples (avoids anchoring bias), plural "rakamlarla" (handles >9 and decimals),
# and preserves original language/casing for scene-text OCR while keeping answers maximally concise.
_CONCISE_TR_CLEAN = (
    "Soruyu yalnızca en kısa doğrudan cevapla yanıtla; açıklama ekleme. "
    "Sayıları yazıyla değil rakamlarla yaz; görseldeki bir yazı soruluyorsa özgün dilinde ve "
    "harf büyüklüğünde aynen ver, diğer cevapları Türkçe ver."
)

PROMPT_PRESETS: dict[str, str] = {
    "official_notebook": _OFFICIAL.format(language="the question's language"),  # Run 0
    "official_tr": _OFFICIAL.format(language="Turkish"),                        # Run 0b
    "concise_tr": _CONCISE_TR,                                                  # Run 1a / 1b / 2a
    "concise_tr_fewshot": _CONCISE_TR,                                          # Run 2b (static exemplars)
    "vlmeval_en_tr": _VLMEVAL_EN_TR,                                            # Run 2c (Qwen-VL native golden)
    "concise_tr_clean": _CONCISE_TR_CLEAN,                                      # Run 2d (clean TR, zero anchors)
    "dynamic_fewshot_tr": _CONCISE_TR_CLEAN,                                    # Run 2e (+ SOV dynamic exemplars)
}
FEW_SHOT_PRESETS = {"concise_tr_fewshot", "dynamic_fewshot_tr"}


def _few_shot_block(few_shot: list[dict]) -> str:
    pairs = "\n\n".join(f"Soru: {r['question']}\nCevap: {r['answer']}" for r in few_shot)
    return f"Örnek soru-cevaplar (cevap biçimine dikkat et):\n\n{pairs}"


def prompt_parts(question: str, preset: str, *, few_shot: list[dict] | None = None) -> list[str]:
    """Ordered text parts placed after the image for ``preset``.

    The few-shot preset prepends one text-only block of ``Soru:/Cevap:`` exemplars and
    otherwise equals ``concise_tr``, so Run 2b differs from Run 2a in that block only.
    """
    instruction = PROMPT_PRESETS[preset]
    if preset in FEW_SHOT_PRESETS:
        if not few_shot:
            raise ValueError(f"preset {preset!r} needs few_shot exemplars")
        return [_few_shot_block(few_shot), question, instruction]
    if few_shot:
        raise ValueError(f"preset {preset!r} takes no few_shot exemplars; use 'concise_tr_fewshot'")
    return [question, instruction]


def build_prompt(question: str, preset: str, *, few_shot: list[dict] | None = None) -> str:
    """The prompt parts joined by newlines (for logging and text-only display)."""
    return "\n".join(prompt_parts(question, preset, few_shot=few_shot))
