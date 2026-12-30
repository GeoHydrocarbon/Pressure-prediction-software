"""Model display information, independent of its stable on-disk identity."""
import json
from pathlib import Path
from .config import CANONICAL_UNITS, UNITS, is_pressure_target


def model_info(path):
    folder = Path(path)
    try:
        meta = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
    except (OSError, ValueError): meta = {}
    algorithm = {'mlp':'MLP','rf':'RF','xgboost':'XGBoost'}.get(meta.get('algorithm'), '模型')
    name = meta.get('display_name') or (algorithm+' · '+meta['created_at'][:19].replace('T',' ') if meta.get('created_at') else folder.name)
    target_curve = str(meta.get('target_curve') or 'Pp').strip() or 'Pp'
    if 'target_unit' in meta and meta['target_unit'] is not None:
        target_unit = str(meta['target_unit']).strip()
    elif target_curve in UNITS:
        target_unit = CANONICAL_UNITS[target_curve]
    else:
        raw = str(((meta.get('project') or {}).get('data', {}).get('feature_units') or {}).get(target_curve, '') or '').strip()
        target_unit = CANONICAL_UNITS['Pp'] if raw in UNITS['Pp'] else (raw if target_curve != 'Pp' else 'MPa')
    target_is_pressure = bool(meta['target_is_pressure']) if 'target_is_pressure' in meta else is_pressure_target(target_curve, target_unit)
    return dict(
        name=name,
        algorithm=algorithm,
        smoke=meta.get('purpose')=='smoke_test',
        target_curve=target_curve,
        target_unit=target_unit,
        target_is_pressure=target_is_pressure,
        features=list(meta.get('features') or []),
    )
