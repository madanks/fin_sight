"""Start-up checks: a missing yfinance is loud, secrets never appear, the script's exit code."""

import importlib.util
import logging
from pathlib import Path

import pytest
import yaml

from src.core import preflight as pf
from src.core.config import CONFIG_PATH, PROJECT_ROOT, build_settings
from src.utils.logging import session_context, setup_logging

KEYS = {
    "OPENAI_API_KEY": "sk-test-SECRET-openai",
    "PINECONE_API_KEY": "pc-SECRET-pinecone",
    "ALPHA_VANTAGE_API_KEY": "AV-SECRET",
}


def settings(env=None):
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    return build_settings(raw, env=KEYS if env is None else env)


def present(*names):
    return lambda name: name in names


def run(env=None, modules=("yfinance", "mcp"), prefix=None):
    return pf.run_checks(
        settings(env), module_present=present(*modules),
        prefix=prefix or PROJECT_ROOT / ".venv",
    )


def by_name(checks):
    return {c.name: c for c in checks}


def test_a_complete_setup_has_no_problems():
    checks = run()
    assert pf.problems(checks) == [] and pf.visible_problems(checks) == []
    assert pf.summary(checks) == f"all {len(checks)} start-up checks passed"


def test_a_missing_yfinance_is_a_visible_warning_that_names_the_consequence():
    checks = run(modules=("mcp",))
    yf = by_name(checks)["yfinance"]
    assert yf.status == pf.WARNING
    assert "Alpha Vantage" in yf.detail and "25" in yf.detail and "requirements.txt" in yf.detail
    assert [c.name for c in pf.visible_problems(checks)] == ["yfinance"]
    assert pf.summary(checks) == "yfinance warning"


def test_a_missing_openai_key_is_an_error_and_visible():
    checks = run(env={k: v for k, v in KEYS.items() if k != "OPENAI_API_KEY"})
    assert by_name(checks)["OPENAI_API_KEY"].status == pf.ERROR
    assert [c.name for c in pf.visible_problems(checks)] == ["OPENAI_API_KEY"]


def test_optional_keys_and_another_python_warn_but_are_not_shown_on_screen():
    checks = run(env={"OPENAI_API_KEY": "x"}, prefix="/somewhere/else")
    names = {c.name for c in pf.problems(checks)}
    assert names == {"python", "PINECONE_API_KEY", "ALPHA_VANTAGE_API_KEY"}
    assert all(c.status == pf.WARNING for c in pf.problems(checks))
    assert pf.visible_problems(checks) == []


def test_a_missing_mcp_package_is_a_warning_that_is_not_shown_on_screen():
    checks = run(modules=("yfinance",))
    assert by_name(checks)["mcp"].status == pf.WARNING and pf.visible_problems(checks) == []
    assert "run directly" in by_name(checks)["mcp"].detail


def test_mcp_turned_off_in_the_config_is_fine():
    s = settings()
    object.__setattr__(s.mcp, "enabled", False)
    checks = pf.run_checks(s, module_present=present("yfinance"), prefix=PROJECT_ROOT / ".venv")
    assert by_name(checks)["mcp"].status == pf.OK and pf.problems(checks) == []


def test_no_articles_is_an_error(tmp_path, monkeypatch):
    s = settings()
    object.__setattr__(s.rag, "knowledge_dir", tmp_path)
    checks = pf.run_checks(
        s, module_present=present("yfinance", "mcp"), prefix=PROJECT_ROOT / ".venv"
    )
    assert by_name(checks)["knowledge base"].status == pf.ERROR


def test_the_real_module_check_finds_installed_and_missing_packages():
    assert pf._module_present("json") and not pf._module_present("no_such_package_xyz")


def test_nothing_secret_or_personal_is_in_a_check_or_a_log_line(tmp_path, caplog):
    setup_logging("INFO", tmp_path / "t.log")
    checks = run()
    with caplog.at_level(logging.INFO), session_context("sess-123"):
        pf.log_checks(checks)
    text = " ".join(c.detail for c in checks) + " " + caplog.text
    for secret in KEYS.values():
        assert secret not in text
    assert str(PROJECT_ROOT) not in text
    assert "preflight check=yfinance status=ok" in caplog.text
    assert "preflight done problems=0 of 7" in caplog.text


def test_warnings_are_logged_at_warning_level_and_errors_at_error_level(caplog):
    checks = run(env={}, modules=())
    with caplog.at_level(logging.INFO):
        pf.log_checks(checks)
    levels = {r.getMessage().split()[1]: r.levelname for r in caplog.records
              if r.getMessage().startswith("preflight check=")}
    assert levels["check=yfinance"] == "WARNING" and levels["check=OPENAI_API_KEY"] == "ERROR"


def load_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "preflight.py"
    spec = importlib.util.spec_from_file_location("preflight_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_script_exits_0_when_ready_and_1_on_an_error(monkeypatch, capsys):
    script = load_script()
    monkeypatch.setattr(script, "get_settings", lambda: settings())
    monkeypatch.setattr(
        script, "run_checks",
        lambda s: pf.run_checks(s, module_present=present("yfinance", "mcp"),
                                prefix=PROJECT_ROOT / ".venv"),
    )
    assert script.main() == 0 and "Ready to start the app." in capsys.readouterr().out
    monkeypatch.setattr(script, "get_settings", lambda: settings(env={}))
    assert script.main() == 1 and "Not ready" in capsys.readouterr().out


def test_a_missing_yfinance_does_not_fail_the_script(monkeypatch, capsys):
    script = load_script()
    monkeypatch.setattr(script, "get_settings", lambda: settings())
    monkeypatch.setattr(script, "run_checks", lambda s: pf.run_checks(
        s, module_present=present(), prefix=PROJECT_ROOT / ".venv"))
    assert script.main() == 0
    out = capsys.readouterr().out
    assert "WARNING yfinance" in out and "Ready to start the app." in out


@pytest.mark.parametrize("value", ["all 7 start-up checks passed", "yfinance warning"])
def test_support_info_shows_the_start_up_summary(value):
    from streamlit.testing.v1 import AppTest

    def page(text):
        import streamlit as st

        from src.web_app.components.support import STARTUP_KEY, debug_info

        st.session_state[STARTUP_KEY] = text
        st.code(debug_info())

    at = AppTest.from_function(page, args=(value,), default_timeout=10).run()
    assert not at.exception
    assert f"start-up checks: {value}" in at.code[0].value


def test_the_real_app_shows_a_setup_warning_when_yfinance_is_missing(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(pf, "_module_present", lambda name: name != "yfinance")
    app = Path(__file__).resolve().parents[1] / "src" / "web_app" / "app.py"
    at = AppTest.from_file(str(app), default_timeout=20).run()
    assert not at.exception
    warnings = [w.value for w in at.warning]
    assert any("Setup problem (yfinance)" in w and "Alpha Vantage" in w for w in warnings)
    summary_line = next(c.value for c in at.code if "start-up checks:" in c.value)
    assert "yfinance warning" in summary_line


def test_the_real_app_shows_no_setup_warning_when_everything_is_in_place(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(pf, "_module_present", lambda name: True)
    app = Path(__file__).resolve().parents[1] / "src" / "web_app" / "app.py"
    at = AppTest.from_file(str(app), default_timeout=20).run()
    assert not at.exception
    assert not any("Setup problem" in w.value for w in at.warning)
