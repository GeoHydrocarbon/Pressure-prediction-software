"""Header-only maps and bounded sections for input SEG-Y and verified results."""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

from .seismic_view import Slice
from .volume_reader import MAX_DISPLAY_CELLS, sample_grid, scaled_coordinates, stamp
from .segy_limits import MAX_TRACES,validate_trace_shape,duplicate_pair_count,SeismicCheckError


MAX_MAP_POINTS = 50_000


def path_samples(vertices, spacing, max_points=2048):
    points = np.asarray(vertices, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not 2 <= len(points) <= 256 or not np.isfinite(points).all():
        raise ValueError('剖面线需要 2～256 个有效坐标点')
    points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-10]]
    if len(points) < 2:
        raise ValueError('剖面起点与终点不能相同')
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    count = min(max_points, max(2, int(np.ceil(lengths[-1] / max(spacing, 1e-9))) + 1))
    distance = np.linspace(0, lengths[-1], count)
    query = np.column_stack([np.interp(distance, lengths, points[:, axis]) for axis in (0, 1)])
    return distance, query


class SeismicDataset:
    """One open file per worker; cubes are never copied into the GUI process."""
    def __init__(self, config):
        import segyio
        self.config = dict(config)
        self.result_reader = None
        self.source = Path(config['path']).resolve()
        initial_stamp = stamp(self.source / 'pressure.sgy' if self.source.is_dir() else self.source)
        self.label = config.get('label') or self.source.stem
        self.unit = config.get('unit', '')
        self.result = self.source.is_dir()
        self.handle = None
        self._trees = {}
        try:
            if self.result:
                from .volume_reader import prepare_index, VolumeReader
                self.result_reader = VolumeReader(prepare_index(self.source))
                idx = self.result_reader.index
                self.handle = self.result_reader.pressure
                self.inline, self.crossline = idx.inline, idx.crossline
                self.offsets, self.ns, self.nt = idx.offsets, idx.ns, idx.nt
                self.interval_ms, self.t0_ms = idx.interval_ms, idx.t0_ms
                self.x, self.y = idx.x, idx.y
                coordinate_units = idx.coordinate_units
                self.unit = 'MPa'
                self.config['time_convention'] = idx.time_convention
            else:
                self.handle = segyio.open(str(self.source), 'r', ignore_geometry=True)
                f = self.handle
                validate_trace_shape(f.tracecount,len(f.samples))
                from .seismic_index_cache import load as load_geometry
                cached = load_geometry(self)
                if cached:
                    self._finish_geometry(self.coordinate_units)
                    if self.signature != initial_stamp:raise ValueError('读取期间地震文件发生变化，请重新载入')
                    return
                fields = config['headers']
                self.inline = np.asarray(f.attributes(fields['inline'])[:],dtype=np.int32)
                self.crossline = np.asarray(f.attributes(fields['crossline'])[:],dtype=np.int32)
                duplicates=duplicate_pair_count(self.inline,self.crossline)
                self.header_summary=dict(traces=f.tracecount,samples=len(f.samples),inline=[int(self.inline.min()),int(self.inline.max())],
                    crossline=[int(self.crossline.min()),int(self.crossline.max())],duplicate_pairs=duplicates)
                if duplicates:
                    raise SeismicCheckError('Inline / Crossline 存在重复位置','headers','请核对 Inline/Crossline 起始字节，或选择相符的预设后重新预检。')
                self.ns = len(f.samples)
                interval_us = int(f.bin[segyio.BinField.Interval])
                if interval_us <= 0 or np.any(np.asarray(f.attributes(117)[:]) != interval_us) or np.any(np.asarray(f.attributes(115)[:]) != self.ns):
                    raise SeismicCheckError('道采样间隔或采样点数不统一','sampling','请核对采样信息并整理 SEG-Y，统一各道的采样间隔和点数。')
                self.interval_ms = interval_us / 1000.
                delay = np.asarray(f.attributes(109)[:], dtype=float)
                self.t0_ms = float(delay.min())
                offsets = (delay - self.t0_ms) / self.interval_ms
                if not np.allclose(offsets, np.round(offsets), atol=1e-7, rtol=0):
                    raise SeismicCheckError('各道起始时间不能对齐共同时间网格','sampling','请整理道起始时间，使其能对齐相同采样网格。')
                self.offsets = np.round(offsets).astype(np.int64)
                self.nt = int(self.offsets.max()) + self.ns
                scalar = np.asarray(f.attributes(fields.get('coordinate_scalar', 71))[:])
                self.x = scaled_coordinates(f.attributes(fields.get('x', 181))[:], scalar)
                self.y = scaled_coordinates(f.attributes(fields.get('y', 185))[:], scalar)
                coordinate_units = np.asarray(f.attributes(fields.get('coordinate_units', 89))[:])
            self.coordinate_units = coordinate_units
            if self.nt > 1_000_000:
                raise SeismicCheckError('共同时间轴超过 100 万个采样点','capacity','请检查各道起始时间，或裁剪时间范围后导入。')
            self.xy_available = (self.x is not None and self.y is not None and
                                 np.isfinite(self.x).all() and np.isfinite(self.y).all() and
                                 (np.ptp(self.x) > 0 or np.ptp(self.y) > 0) and
                                 (coordinate_units is None or np.isin(coordinate_units, [0, 1]).all()))
            self.file_path = self.source / 'pressure.sgy' if self.result else self.source
            self.signature = stamp(self.file_path)
            if self.signature != initial_stamp:raise ValueError('读取期间地震文件发生变化，请重新载入')
            self.map_indices = np.linspace(0, len(self.inline) - 1, min(MAX_MAP_POINTS, len(self.inline)), dtype=int)
            self.geometry_cache_hit = False
            if not self.result:
                from .seismic_index_cache import save as save_geometry
                save_geometry(self)
        except BaseException as exc:
            if isinstance(exc,SeismicCheckError):exc.details.update(getattr(self,'header_summary',{}))
            self.close()
            raise

    def _finish_geometry(self, coordinate_units):
        self.file_path = self.source
        self.signature = stamp(self.file_path)
        self.map_indices = np.linspace(0, len(self.inline)-1, min(MAX_MAP_POINTS, len(self.inline)), dtype=int)

    def close(self):
        if self.result_reader is not None:
            self.result_reader.close()
            self.result_reader = None
        elif self.handle is not None:
            self.handle.close()
        self.handle = None
        self._trees.clear()
        for field in ('inline','crossline','offsets','x','y','coordinate_units'):
            value=getattr(self,field,None)
            if isinstance(value,np.memmap):
                value._mmap.close();setattr(self,field,np.array([],dtype=value.dtype))

    def check_fresh(self):
        if stamp(self.file_path) != self.signature:
            raise ValueError('地震文件发生变化，请重新载入底图')
        if self.result:
            from .volume_reader import require_fresh
            require_fresh(self.result_reader.index.path)

    def coordinates(self, mode, rows=None):
        rows=slice(None) if rows is None else rows
        if mode == 'xy':
            if not self.xy_available:
                raise ValueError('没有可用的平面 XY 坐标，请使用线号底图')
            return np.column_stack((self.x[rows], self.y[rows]))
        if mode != 'lines':
            raise ValueError('底图坐标必须为 xy 或 lines')
        return np.column_stack((self.crossline[rows], self.inline[rows])).astype(float)

    def tree(self, mode):
        if mode not in self._trees:
            points=self.coordinates(mode);tree = cKDTree(points)
            selected = self.map_indices[:5000]
            nearest = tree.query(points[selected], k=min(2, len(self.inline)))[0]
            steps = nearest[:, 1] if nearest.ndim == 2 else np.array([1.])
            steps = steps[np.isfinite(steps) & (steps > 0)]
            self._trees[mode] = tree, float(np.median(steps)) if len(steps) else 1.
        return self._trees[mode]

    def metadata(self):
        from .plane_attribute import spatial_signature
        return dict(path=str(self.source), label=self.label, unit=self.unit, result=self.result,
                    traces=len(self.inline), samples=self.ns, xy_available=bool(self.xy_available),
                    inline_range=[int(self.inline.min()), int(self.inline.max())],
                    crossline_range=[int(self.crossline.min()), int(self.crossline.max())],
                    time_range=[self.t0_ms, self.t0_ms + (self.nt - 1) * self.interval_ms],
                    interval_ms=self.interval_ms, map_points=len(self.map_indices),
                    time_convention=self.config.get('time_convention', 'twt'),geometry_cache_hit=getattr(self,'geometry_cache_hit',False),spatial_signature=spatial_signature(self),stamp=self.signature)

    def well_context(self):
        if not hasattr(self,'_well_context'):
            from .well_overlays import WellContext
            self._well_context=WellContext(self)
        return self._well_context

    def well_locations(self):
        return self.well_context().map_wells()

    def geometry(self):
        rows = self.map_indices
        return dict(inline=self.inline[rows], crossline=self.crossline[rows],
                    x=self.x[rows] if self.xy_available else np.array([]),
                    y=self.y[rows] if self.xy_available else np.array([]))

    def values(self, row, sample):
        if self.result_reader:
            return self.result_reader.values(row, sample)
        data = np.asarray(self.handle.trace[int(row), sample], dtype=np.float32).reshape(-1)
        valid=np.isfinite(data)
        if self.config.get('positive_only'):valid &= data>0
        return np.where(valid, data, np.nan)

    def map_slice(self, time_ms):
        self.check_fresh()
        if not np.isfinite(time_ms):
            raise ValueError('时间必须为有限数')
        sample = int(round((float(time_ms) - self.t0_ms) / self.interval_ms))
        if not 0 <= sample < self.nt:
            raise ValueError('时间超出地震范围')
        values = np.full(len(self.map_indices), np.nan, dtype=np.float32)
        if self.result_reader:
            self.result_reader.last_request = dict(sample_values_read=0, traces_read=0)
        for i, row in enumerate(self.map_indices):
            local = sample - self.offsets[row]
            if 0 <= local < self.ns:
                values[i] = self.values(row, int(local))[0]
        self.check_fresh()
        return values, self.t0_ms + sample * self.interval_ms

    def section(self, mode, *, coordinate_mode='lines', position=None, vertices=None, overlay_curves=None):
        self.check_fresh()
        if mode in ('inline', 'crossline'):
            if position is None or not np.isfinite(position):
                raise ValueError('请选择剖面位置')
            fixed, variable = (self.inline, self.crossline) if mode == 'inline' else (self.crossline, self.inline)
            available = np.unique(fixed)
            value = int(available[np.argmin(np.abs(available.astype(np.float64) - float(position)))])
            selected = np.flatnonzero(fixed == value)
            selected = selected[np.argsort(variable[selected])]
            low, high = int(variable[selected].min()), int(variable[selected].max())
            if high - low > 1_000_000:
                raise ValueError('线号跨度过大，请核对道头或使用任意线')
            sx, sy = sample_grid(high - low + 1, self.nt, MAX_DISPLAY_CELLS)
            axis = np.arange(low, high + 1, sx)
            rows = np.full(len(axis), -1, dtype=int)
            aligned = (variable[selected] - low) % sx == 0
            rows[(variable[selected[aligned]] - low) // sx] = selected[aligned]
            line = self.coordinates(coordinate_mode,selected)
            # Simplify only the displayed location line; sampled rows keep actual geometry.
            overlay_rows=np.linspace(0,len(line)-1,min(256,len(line)),dtype=int)
            line = line[overlay_rows]
            overlay_line=line;overlay_axis=variable[selected][overlay_rows].astype(float)
            xlabel = 'Crossline' if mode == 'inline' else 'Inline'
            title = f'{mode.title()} {value}'
            selection = dict(position=value)
        elif mode in ('arbitrary', 'polyline'):
            tree, spacing = self.tree(coordinate_mode)
            axis, query = path_samples(vertices, spacing)
            distance, nearest = tree.query(query)
            rows = np.where(distance <= spacing * .8, nearest, -1)
            # Keep holes in the acquisition footprint as gaps, never extrapolate across them.
            sy = max(1, int(np.ceil(self.nt * len(rows) / MAX_DISPLAY_CELLS)))
            line = np.asarray(vertices, dtype=float)
            overlay_line=line;overlay_axis=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]
            xlabel = 'Distance (map coordinate units)' if coordinate_mode == 'xy' else 'Distance (line grid units)'
            title = 'Arbitrary section' if mode == 'arbitrary' else 'Polyline section'
            selection = dict(vertices=line.tolist())
        else:
            raise ValueError('未知剖面方式')
        samples = np.arange(0, self.nt, sy)
        data = np.full((len(samples), len(rows)), np.nan, dtype=np.float32)
        if self.result_reader:
            self.result_reader.last_request = dict(sample_values_read=0, traces_read=0)
        for row in np.unique(rows[rows >= 0]):
            local = samples - self.offsets[row]
            good = (local >= 0) & (local < self.ns)
            if good.any():
                trace = self.values(row, slice(int(local[good][0]), int(local[good][-1]) + 1, sy))
                data[np.ix_(good, rows == row)] = trace[:, None]
        self.check_fresh()
        finite = data[np.isfinite(data)]
        limits = np.quantile(finite, [.01, .99]).tolist() if len(finite) else [0., 1.]
        section = Slice(data, axis, self.t0_ms + samples * self.interval_ms,
                        xlabel, 'Time (ms)', self.label + ' · ' + title, True)
        if len(overlay_curves or [])>64:raise ValueError('每个剖面最多同时叠加 64 条井曲线')
        wells,warnings=self.well_context().section(overlay_line,overlay_axis,coordinate_mode,overlay_curves)
        return section, dict(limits=limits, unit=self.unit, line=line.tolist(), mode=mode,
                             well_overlays=wells,overlay_warnings=warnings,well_distance_unit='XY 坐标单位' if coordinate_mode=='xy' else '线号单位',
                             coordinate_mode=coordinate_mode, time_stride=sy,
                             missing_columns=int((rows < 0).sum()), source=str(self.source),positive_only=bool(self.config.get('positive_only')), **selection)
