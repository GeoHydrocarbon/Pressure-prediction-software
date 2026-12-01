"""Shared disk geometry, never an in-memory seismic amplitude cube.

Each generation is immutable. Atomic metadata publication allows independent
Map, extraction and import workers to use the same memory-mapped arrays.
"""
import hashlib
import json
import time
from pathlib import Path
from uuid import uuid4

import numpy as np

FIELDS = ('inline', 'crossline', 'offsets', 'x', 'y', 'coordinate_units')
PROPERTIES = ('ns', 'nt', 'interval_ms', 't0_ms', 'xy_available', 'header_summary')


def location(config):
    from .runtime import user_data_root
    headers = dict(inline=189, crossline=193, x=181, y=185,
                   coordinate_scalar=71, coordinate_units=89)
    headers.update(config.get('headers', {}))
    identity = dict(path=str(Path(config['path']).resolve()), headers=headers, version=1)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    root = Path(config.get('geometry_cache_root') or user_data_root() / 'outputs' / 'seismic_index_cache')
    return root / key, identity


def load(dataset):
    from .volume_reader import stamp
    folder, identity = location(dataset.config)
    try:
        meta = json.loads((folder / 'index.json').read_text(encoding='utf-8'))
        if meta['identity'] != identity or meta['stamp'] != stamp(dataset.source):return False
        arrays = {}
        for field in FIELDS:
            path = folder / meta['arrays'][field]
            if path.parent != folder or path.suffix != '.npy':return False
            if stamp(path)!=meta['array_stamps'][field]:return False
            arrays[field] = np.load(path, mmap_mode='r', allow_pickle=False)
            if arrays[field].ndim != 1 or len(arrays[field]) != dataset.handle.tracecount:return False
        if meta['properties']['ns'] != len(dataset.handle.samples):return False
        for key, value in {**arrays, **meta['properties']}.items():setattr(dataset, key, value)
        dataset.geometry_cache_hit = True
        return True
    except (OSError, ValueError, KeyError, EOFError, TypeError):return False


def save(dataset):
    from .volume_reader import stamp
    folder, identity = location(dataset.config)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        generation = uuid4().hex
        arrays = {}
        for field in FIELDS:
            arrays[field] = generation + '_' + field + '.npy'
            np.save(folder / arrays[field], getattr(dataset, field), allow_pickle=False)
        if stamp(dataset.source) != dataset.signature:
            raise ValueError('建立几何索引期间地震文件发生变化，请重新载入')
        meta = dict(identity=identity, stamp=dataset.signature, arrays=arrays,array_stamps={key:stamp(folder/name) for key,name in arrays.items()},
                    properties={key:getattr(dataset, key) for key in PROPERTIES})
        temp = folder / (generation + '.json')
        temp.write_text(json.dumps(meta, ensure_ascii=False, default=lambda value:value.item()), encoding='utf-8')
        temp.replace(folder / 'index.json')
        # Switch to read-only maps, releasing the original header arrays.
        load(dataset)
        dataset.geometry_cache_hit = False
        # Old generations may be mapped by another worker. Windows keeps them
        # locked; leave those alone and reclaim only unused files.
        for path in folder.glob('*.npy'):
            if path.name not in arrays.values() and path.stat().st_mtime < time.time()-3600:
                try:path.unlink()
                except OSError:pass
    except OSError:
        # A read-only cache location must not prevent scientific data access.
        pass
