"""Algorithm-independent model loading; legacy MLP imports remain supported."""
from pathlib import Path
import json

from .algorithms.registry import get_algorithm
from .config import CANONICAL_UNITS, UNITS, is_pressure_target


class ModelBundle:
    def __init__(self, folder, device=None):
        folder = Path(folder).resolve()
        metadata = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
        if metadata.get('schema_version') != 1 or metadata.get('status') != 'completed':
            raise ValueError('模型包版本或完成状态不受支持')
        self._backend = get_algorithm(metadata.get('algorithm')).load(folder, device=device)

    @property
    def target_curve(self) -> str:
        return str(self._backend.metadata.get('target_curve') or 'Pp')

    @property
    def target_unit(self) -> str:
        meta = self._backend.metadata
        if 'target_unit' in meta and meta['target_unit'] is not None:
            return str(meta['target_unit'])
        target = self.target_curve
        if target in UNITS:
            return CANONICAL_UNITS[target]
        proj_units = (meta.get('project') or {}).get('data', {}).get('feature_units', {})
        raw = str(proj_units.get(target, '') or '')
        if raw in UNITS['Pp']:
            return CANONICAL_UNITS['Pp']
        return raw if target != 'Pp' else 'MPa'

    @property
    def target_is_pressure(self) -> bool:
        meta = self._backend.metadata
        if 'target_is_pressure' in meta:
            return bool(meta['target_is_pressure'])
        return is_pressure_target(self.target_curve, self.target_unit)

    def __getattr__(self, name):
        return getattr(self._backend, name)

    def predict(self, features, batch_size=8192):
        return self._backend.predict(features, batch_size=batch_size)


def __getattr__(name):
    # Keep legacy callers working without importing torch into UI-only processes.
    if name in ('PointMLP', 'eaton_pressure', 'loss_terms'):
        from .algorithms import mlp
        return getattr(mlp, name)
    raise AttributeError(name)
