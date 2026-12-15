"""verify.py loaded as module `verify` for the analysis tools next to this file: `from verify_loader import V`.

verify.py is a script, not a package, so it is imported from its path: VERIFY_PY, or the repo's own verify.py.
REPO is the repo root.
"""
import importlib.util, os, sys

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
VERIFY = os.environ.get('VERIFY_PY') or os.path.join(REPO, 'verify.py')
spec = importlib.util.spec_from_file_location('verify', VERIFY)
V = importlib.util.module_from_spec(spec)
sys.modules['verify'] = V
spec.loader.exec_module(V)
