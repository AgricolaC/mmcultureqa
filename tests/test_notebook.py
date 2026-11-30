import ast
import importlib
import re
from pathlib import Path

import nbformat
import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "qa_turkey_tr_baseline.ipynb"
REQUIRED = ["download_turkey_split", "build_stratified_subset", "score_raw_and_cleaned", "paired_bootstrap_ci",
            "export_submission", "AgricolaC/mmcultureqa", "run_official_format_checker", "make_floor_predictions",
            "select_few_shot_examples", "summarize_by_category", "run_experiment"]


@pytest.fixture(scope="module")
def nb():
    return nbformat.read(NOTEBOOK, as_version=4)


def _code_cells(nb):
    return [c for c in nb.cells if c.cell_type == "code"]


def _python_source(source: str) -> str:
    """Replace IPython magics (``!cmd``, ``%cmd``) with ``pass`` at the same indentation."""
    out = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("!", "%")):
            out.append(line[: len(line) - len(stripped)] + "pass")
        else:
            out.append(line)
    return "\n".join(out)


def _all_source(nb) -> str:
    return "\n".join(c.source for c in nb.cells)


def test_notebook_is_valid_nbformat(nb):
    nbformat.validate(nb)


def test_every_code_cell_parses(nb):
    cells = _code_cells(nb)
    assert len(cells) >= 7
    for i, cell in enumerate(cells):
        ast.parse(_python_source(cell.source), filename=f"cell{i}")


def test_notebook_has_no_outputs(nb):
    for cell in _code_cells(nb):
        assert cell.outputs == [] and cell.execution_count is None


@pytest.mark.parametrize("symbol", REQUIRED)
def test_required_symbols_referenced(nb, symbol):
    assert symbol in _all_source(nb)


def test_package_imports_in_notebook_exist(nb):
    seen = 0
    for cell in _code_cells(nb):
        for node in ast.walk(ast.parse(_python_source(cell.source))):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("mmcqa_tr"):
                module = importlib.import_module(node.module)
                for alias in node.names:
                    assert hasattr(module, alias.name), f"{node.module}.{alias.name}"
                    seen += 1
    assert seen >= 10


def test_sections_in_order(nb):
    headings = [c.source.splitlines()[0] for c in nb.cells if c.cell_type == "markdown" and c.source.startswith("## ")]
    numbers = [int(m.group(1)) for h in headings if (m := re.match(r"## (\d)\.", h))]
    assert numbers == [1, 2, 3, 4, 5, 6, 7]


def test_config_and_hygiene_switches(nb):
    src = _all_source(nb)
    assert re.search(r"^SMOKE_LIMIT = 25\b", src, re.M)
    assert re.search(r"^DEV_SUBSET_N = 330\b", src, re.M)
    assert re.search(r'^RUN2_MODEL = "qwen3_vl_8b"', src, re.M)
    assert re.search(r"^ENABLE_THINKING = False\b", src, re.M)
    assert "pip install -q --no-deps" in src and "git+{REPO_URL}" in src
    assert "torch==2.6.0" in src and "transformers==4.57.6" in src and "bert-score==0.3.12" in src
    assert "mmcultureqa-semeval27/mmcultureqa" in src
    assert "/content/drive/MyDrive/mmcqa_tr" in src
    assert "nvidia-smi" in src
    assert ".capitalize(" not in src
    # Review B1/B2/A3/A6/A9 regression guards:
    assert "SMOKE_PASSED = True" in src and "assert SMOKE_PASSED" in src
    assert "LADDER_BUDGET_H" in src and "MAX_DEGENERATE_RATE" in src
    assert '--no-deps "git+https://github.com/huggingface/transformers.git"' not in src
    assert "transformers>=5.0,<6" in src
    assert "https://{_token}@" not in src
    assert "heldout_recs" in src
    assert "QuestionTemplateRetriever" in src
    assert "vlmeval_en_tr" in src and "concise_tr_clean" in src and "dynamic_fewshot_tr" in src


def test_ablation_ladder_is_one_factor_at_a_time(nb):
    src = _all_source(nb)
    for run, preset, tokens in [("run0", "official_notebook", "512"), ("run0b", "official_tr", "512"),
                                ("run1a", "concise_tr", "512"), ("run1b", "concise_tr", "1024")]:
        assert re.search(rf'"{run}": dict\(model_key="qwen25_omni_3b", prompt_preset="{preset}", '
                         rf"max_visual_tokens={tokens}\)", src), run
    assert re.search(r'"run2a": dict\(model_key=RUN2_MODEL, prompt_preset="concise_tr"', src)
    assert re.search(r'"run2b": dict\(model_key=RUN2_MODEL, prompt_preset="concise_tr_fewshot"[^)]*few_shot=few_shot',
                     src)
