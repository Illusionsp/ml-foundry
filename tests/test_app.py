from __future__ import annotations

import pathlib

from streamlit.testing.v1 import AppTest

from tests.conftest import MODULES


def test_streamlit_app_renders_and_scores_live(repo_root: pathlib.Path) -> None:
    at = AppTest.from_file(str(repo_root / "app.py"), default_timeout=120)
    at.run()
    assert len(at.exception) == 0, [e.message for e in at.exception]
    assert len(at.error) == 0, [e.value for e in at.error]

    module_select = at.selectbox(key="module_select")
    assert len(module_select.options) == len(MODULES)
    assert module_select.value == MODULES[0]
    # Sidebar labels are rendered through app.MODULES[...]["title"] (format_func);
    # the underlying selectbox value remains the module folder key.
    assert "Linear & Generalized Linear Models" in module_select.options[0]

    submit = [b for b in at.button if "live prediction" in (b.label or "").lower()]
    assert len(submit) == 1
    submit[0].click().run()
    assert len(at.exception) == 0, [e.message for e in at.exception]
    assert len(at.error) == 0, [e.value for e in at.error]
    labels = [m.label for m in at.metric]
    assert "Decision" in labels
