"""Chdir to src/ and run MoMu-FL (same idea as Federated-Learning-PyTorch-master top-level entry)."""
import os
import runpy
import sys

_root = os.path.dirname(os.path.abspath(__file__))
_src = os.path.join(_root, 'src')
if _src not in sys.path:
    sys.path.insert(0, _src)
os.chdir(_src)
runpy.run_path(os.path.join(_src, 'main.py'), run_name='__main__')
