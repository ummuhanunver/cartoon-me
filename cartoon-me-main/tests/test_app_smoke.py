"""Smoke tests for the Streamlit app using streamlit.testing.v1.AppTest."""

import subprocess
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_direct_python_run_prints_guidance_and_exits():
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "app.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "streamlit run app.py" in proc.stdout


def test_app_renders_and_switches_filters():
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
    at.run(timeout=15)
    assert not at.exception
    assert at.session_state["selected_filter"] == "Cartoon"

    # Switch to Halftone via its Choose button
    at.button(key="choose_Halftone").click().run(timeout=15)
    assert not at.exception
    assert at.session_state["selected_filter"] == "Halftone"

    # Adjust a filter parameter and reset to defaults
    at.slider(key="widget_param_Halftone_dot_size").set_value(16).run(timeout=15)
    assert at.session_state["filter_params"]["Halftone"]["dot_size"] == 16

    at.button(key="reset_defaults_Halftone").click().run(timeout=15)
    assert not at.exception
    assert at.session_state["filter_params"]["Halftone"]["dot_size"] == 8


def test_mix_effect_button_and_clear_mix():
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"))
    at.run(timeout=15)
    assert not at.exception

    # Click the Mix Effect button
    at.button(key="mix_effect_btn").click().run(timeout=15)
    assert not at.exception
    selected = at.session_state["selected_filter"]
    mix_cfg = at.session_state["mix_settings"][selected]
    assert mix_cfg["mix_filter"] != "None"
    assert mix_cfg["mix_filter"] != selected
    assert mix_cfg["mix_amount"] > 0

    # Clear mix restores single-filter mode
    at.button(key="clear_mix_btn").click().run(timeout=15)
    assert not at.exception
    assert at.session_state["mix_settings"][selected]["mix_filter"] == "None"
