"""Smoke test: the full multipage application starts in both languages."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parents[1] / "app.py")


@pytest.mark.parametrize("lang", ["id", "en"])
def test_app_starts(lang):
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["lang"] = lang
    at.run()
    assert not at.exception
    assert at.title[0].value == "MoDiLab"


@pytest.mark.parametrize("lang", ["id", "en"])
@pytest.mark.parametrize("page", ["m01", "m02", "m03", "m04", "m05", "m06"])
def test_every_module_page_runs(lang, page):
    script = (
        "import streamlit as st\n"
        f"st.session_state['lang'] = '{lang}'\n"
        "from modilab.ui import pages\n"
        f"pages.{page}()\n")
    at = AppTest.from_string(script, default_timeout=120)
    at.run()
    assert not at.exception
