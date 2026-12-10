import os

from copilot.config import load_env_file


def test_env_file_loaded_and_overrides_terminal(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text('# comment\nFOO_KEY="from-file"\nexport BAR_KEY=bar\nPLACEHOLDER="sk-ant-..."\nEMPTY=\n')
    monkeypatch.setenv("FOO_KEY", "stale-terminal-value")
    monkeypatch.delenv("BAR_KEY", raising=False)
    monkeypatch.delenv("PLACEHOLDER", raising=False)
    loaded = load_env_file(f)
    assert os.environ["FOO_KEY"] == "from-file"          # file wins over a stale export
    assert os.environ["BAR_KEY"] == "bar"                # "export" prefix tolerated
    assert "PLACEHOLDER" not in os.environ               # template placeholders ignored
    assert loaded == {"FOO_KEY", "BAR_KEY"}


def test_missing_file_is_fine(tmp_path):
    assert load_env_file(tmp_path / "nope.env") == set()
