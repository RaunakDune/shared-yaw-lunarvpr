"""Invoke the frozen comparison in evaluation mode."""
import subprocess
import sys

subprocess.run([sys.executable, "-B", "compare.py", "evaluate"], check=True)
