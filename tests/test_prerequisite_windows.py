"""QGEN_PREREQ_MAX_CHARS: a large group of sections is sent in overlapping windows."""

import json

from qgen.config import Settings
from qgen.llm.base import LLMResponse
from qgen.lo.prerequisites import infer_prerequisites, prerequisite_windows


def _los(count):
    return [{"id": i, "vzdelávací_objekt": f"Celok {i}", "bloom_level": "Pochopiť",
             "citovane_zdroje": [f"D1:{i}"]} for i in range(1, count + 1)]


class ChainLLM:
    """Every section depends on the previous one in the prompt."""

    def __init__(self):
        self.prompts = []

    def generate(self, prompt, *, model, json_mode=True, temperature=0.2, max_tokens=None):
        self.prompts.append(prompt)
        ids = [int(line.split(",")[0][4:]) for line in prompt.splitlines() if line.startswith("id: ")]
        items = [{"id": i, "prerekvizity": [ids[n - 1]] if n else []} for n, i in enumerate(ids)]
        return LLMResponse(text=json.dumps({"items": items}), model=model)


def test_windows_off_or_fitting_group_is_one_call():
    group = _los(50)
    assert prerequisite_windows(group, 0) == [(0, 0, 50)]
    assert prerequisite_windows(group, 10**9) == [(0, 0, 50)]


def test_windows_cover_every_section_once_with_overlap():
    group = _los(200)
    windows = prerequisite_windows(group, 3000, overlap=5)
    assert len(windows) > 1
    assert windows[0][:2] == (0, 0) and windows[-1][2] == 200
    for (_, _, end), (context, start, _) in zip(windows, windows[1:]):
        assert start == end and context == start - 5


def test_infer_prerequisites_in_windows_keeps_border_prerequisites():
    settings = Settings.model_construct(prereq_max_chars=3000, llm_model_lo="m", llm_model="m",
                                        llm_retries=1, llm_max_concurrency=1, llm_retry_delay_s=0)
    llm = ChainLLM()
    los = infer_prerequisites(_los(200), llm=llm, verbose=False, settings=settings)
    assert len(llm.prompts) > 1
    assert los[0]["prerekvizity"] == []
    assert all(lo["prerekvizity"] == [lo["id"] - 1] for lo in los[1:])
