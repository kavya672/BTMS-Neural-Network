
import subprocess
import sys


def test_cli_help():
    result = subprocess.run(
        [sys.executable, "main.py", "--help"],
        capture_output=True,
        text=True
    )

    assert result.returncode == 0
    assert "generate" in result.stdout
    assert "train" in result.stdout
    assert "evaluate" in result.stdout
    assert "predict" in result.stdout
