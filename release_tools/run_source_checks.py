"""Run every source test file in a fresh process to isolate Qt event loops."""
import os
import ast
from pathlib import Path
import subprocess
import sys


def main():
    root=Path(__file__).resolve().parents[1];failures=[]
    env=dict(os.environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8',PYTHONFAULTHANDLER='1',QT_QPA_PLATFORM='offscreen')
    for file in sorted((root/'tests').glob('test_*.py'),key=lambda p:(p.name!='test_rock_physics_gui.py',p.name)):
        print('\nSource test file: '+file.name,flush=True)
        commands=[['discover','-s','tests','-p',file.name,'-v']]
        # This suite creates a complete MDI application for every method.
        # Shiboken/Matplotlib can reuse stale native wrappers after many such
        # windows in one process. Run each contract once in a fresh process;
        # assertions and failures remain unchanged (no retries or skips).
        if file.name in ('test_gui_contracts.py','test_basin_modeling.py'):
            tree=ast.parse(file.read_text(encoding='utf-8'))
            commands=[[f'tests.{file.stem}.{cls.name}.{method.name}','-v']
                for cls in tree.body if isinstance(cls,ast.ClassDef)
                for method in cls.body if isinstance(method,ast.FunctionDef) and method.name.startswith('test_')]
            if not commands:raise RuntimeError('No isolated cases discovered in '+file.name)
        for command in commands:
            try:
                result=subprocess.run([sys.executable,'-m','unittest',*command],cwd=root,env=env,timeout=300)
                if result.returncode:
                    print('FAILED test files: '+file.name+' (exit '+str(result.returncode)+')',flush=True);return 1
            except subprocess.TimeoutExpired:
                print('FAILED test files: '+file.name+' (timeout)',flush=True);return 1
    if failures:print('FAILED test files: '+', '.join(failures),flush=True);return 1
    print('All isolated source test files passed.',flush=True);return 0


if __name__=='__main__':raise SystemExit(main())
