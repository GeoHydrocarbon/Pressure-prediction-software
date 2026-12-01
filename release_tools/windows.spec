from pathlib import Path
from PyInstaller.utils.hooks import collect_submodules, collect_dynamic_libs, collect_data_files, copy_metadata

root = Path(SPECPATH).parent
datas = [(str(root / 'project.example.yaml'), '.')]
# XGBoost imports its DLL through ctypes; import analysis alone misses it.
datas += collect_data_files('xgboost')
binaries = collect_dynamic_libs('xgboost')
if not any(Path(item[0]).name.lower() == 'xgboost.dll' for item in binaries):
    raise RuntimeError('XGBoost DLL was not collected; refusing an incomplete Windows package')
# The model catalog reads source signatures; preserve the replaceable library
# source, its license, and local modification/provenance notices together.
for path in (root/'overpressure'/'vendor'/'rockphypy').iterdir():
    if path.is_file():datas.append((str(path),'overpressure/vendor/rockphypy'))
for name in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'xgboost', 'torch', 'PySide6', 'shiboken6', 'matplotlib', 'segyio', 'openpyxl', 'PyYAML'):
    datas += copy_metadata(name)
a = Analysis(
    [str(root / 'release_tools' / 'entry.py')],
    pathex=[str(root)],
    binaries=binaries, datas=datas,
    hiddenimports=collect_submodules('overpressure') + collect_submodules('xgboost') + ['scipy.spatial._qhull', 'sklearn.utils._typedefs', 'openpyxl', 'matplotlib.backends.backend_qtagg'],
    hookspath=[], runtime_hooks=[],
    excludes=['tensorflow', 'IPython', 'jupyter', 'notebook', 'pytest', 'PyQt5', 'PyQt6', 'tkinter'],
    noarchive=False,
)
pyz = PYZ(a.pure)
gui = EXE(pyz, a.scripts, [], exclude_binaries=True, name='PressurePrediction', console=False, debug=False, strip=False, upx=False)
worker = EXE(pyz, a.scripts, [], exclude_binaries=True, name='PressureWorker', console=True, debug=False, strip=False, upx=False)
coll = COLLECT(gui, worker, a.binaries, a.datas, strip=False, upx=False, name='PressurePrediction')
import shutil
shutil.copytree(root/'docs',Path(DISTPATH)/'PressurePrediction'/'docs',dirs_exist_ok=True)
