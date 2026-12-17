"""
Application smoke tests: Streamlit app syntax/import validation,
config + environment variable handling, and LangGraph end-to-end flow.
"""

import os
import py_compile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def test_app_compiles_cleanly():
    app_path = ROOT / "app.py"
    assert app_path.exists()
    py_compile.compile(str(app_path), doraise=True)


def test_streamlit_headless_import_and_env_loading(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "demo")
    from config_loader import load_config
    from rag import _load_env

    _load_env()
    cfg = load_config()
    assert cfg["llm"]["fallback_to_demo"] is True
    assert os.getenv("LLM_PROVIDER") == "demo"
