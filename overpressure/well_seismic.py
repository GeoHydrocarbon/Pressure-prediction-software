"""Bounded well/seismic extraction and comparison, independent of Qt."""
from pathlib import Path
from types import SimpleNamespace
from copy import deepcopy
import json
import numpy as np
import pandas as pd
from collections import OrderedDict
from .config import UNITS, CANONICAL_UNITS, unit_factor
from .data import read_table, sha256_file
from .well_spatial import interpolate_path, sample_well_pressure


MAX_SAMPLES = 500_000
MAX_TOTAL_SAMPLES = 2_000_000


class ExtractionSession:
    """One active geometry/tree and a bounded raw trace cache per worker."""
    def __init__(self):
        self.dataset = None; self.key = None; self.context_key=None; self.traces = OrderedDict(); self.trace_bytes = 0

    def dataset_for(self, config):
        from .seismic_browser import SeismicDataset
        from .volume_reader import stamp
        path=Path(config['path']).resolve(); file=path/'pressure.sgy' if path.is_dir() else path
        stamps=[stamp(file)]
        if path.is_dir():stamps.extend([stamp(path/'validity.sgy'),stamp(path/'result.json')])
        key=json.dumps([str(path),stamps,config.get('headers'),config.get('time_convention'),config.get('positive_only',False)],sort_keys=True)
        if self.key != key:
            self.close(); self.dataset=SeismicDataset(config); self.key=key
        context={k:config.get(k) for k in ('well_assets','well_library','time_depth_relations','project_path','well_max_distance')}
        asset_stamps=[]
        for asset in config.get('well_assets',[]):
            if asset.get('kind') not in ('coordinates','trajectory'):continue
            try:asset_stamps.append(stamp(asset['path']))
            except OSError:asset_stamps.append(None)
        context_key=json.dumps([context,asset_stamps],sort_keys=True)
        ds=self.dataset;ds.check_fresh();ds.config=deepcopy(config)
        if ds.result:ds.config['time_convention']=ds.result_reader.index.time_convention
        ds.label=config.get('label',ds.label);ds.unit='MPa' if ds.result else config.get('unit','')
        if context_key!=self.context_key and hasattr(ds,'_well_context'):del ds._well_context
        self.context_key=context_key
        return ds

    def trace(self, ds, row):
        if row not in self.traces:
            value=ds.values(row,slice(None)).copy()
            if value.nbytes > 32*1024**2:return value
            while self.traces and self.trace_bytes+value.nbytes > 32*1024**2:
                _,old=self.traces.popitem(last=False);self.trace_bytes-=old.nbytes
            self.traces[row]=value;self.trace_bytes+=value.nbytes
        self.traces.move_to_end(row)
        return self.traces[row].copy()

    def close(self):
        if self.dataset is not None:self.dataset.close()
        self.dataset=None;self.key=None;self.context_key=None;self.traces.clear();self.trace_bytes=0


def batch_extract(request, progress=lambda message:None, session=None):
    """Process each source once for all selected wells; publish small files.

    Completed well files survive cancellation. The UI registers only a final,
    explicitly returned batch manifest; no GUI/project writes occur here.
    """
    own=session is None;session=session or ExtractionSession()
    directory=Path(request['batch_directory']);directory.mkdir(parents=True,exist_ok=True)
    wells=list(dict.fromkeys(request['wells']))
    from uuid import uuid4
    # Keep one well's arrays in RAM even for thousands of selected wells.
    files={name:directory/(uuid4().hex+'.json') for name in wells};errors={}
    try:
        for number,source in enumerate(request['sources']):
            for name in wells:
                progress(f'提取 {name} · {number+1}/{len(request["sources"])} 个地震体')
                item=dict(request,well=name,sources=[dict(source,pair='')],curves=[],allow_time_only=True)
                try:
                    before=request_key(item)
                    result=extract(item,progress,session=session)
                    if request_key(item)!=before:raise ValueError('提取期间输入数据发生变化，请重新提取')
                    curve=next(c for c in result['curves'] if c['kind']=='seismic')
                    curve['key']=str(number);curve['name']=f'井旁 {number+1} · '+source['config'].get('label',Path(source['config']['path']).name)
                    path=files[name]
                    combined=json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(well=name,mode=request.get('mode','nearest'),max_distance=request.get('max_distance',25),curves=[],statistics=[],warnings=[])
                    if sum(len(c['values']) for c in combined['curves'])+len(curve['values'])>MAX_TOTAL_SAMPLES:raise ValueError('单井批量提取超过 200 万点，请减少属性体或分批提取')
                    combined['curves'].append(curve);combined['warnings'].extend(result['warnings'])
                    temp=path.with_suffix('.partial.json');temp.write_text(json.dumps(combined,ensure_ascii=False,allow_nan=False),encoding='utf-8');temp.replace(path)
                except Exception as exc:errors.setdefault(name,[]).append(str(exc))
        return dict(batch_files=[str(path) for path in files.values() if path.exists()],errors=errors,wells=len(wells))
    finally:
        if own:session.close()


def normalized(values, unit):
    for key, units in UNITS.items():
        if unit in units:
            return np.asarray(values, float) * unit_factor(key, unit), CANONICAL_UNITS[key]
    return np.asarray(values, float), unit.strip()


def serial(values):
    a = np.asarray(values, float)
    return np.where(np.isfinite(a), a, None).tolist()


def interpolate_valid(z, values, query):
    """No extrapolation, bridging nulls, duplicate depths, or large gaps."""
    z, values, query = map(lambda a: np.asarray(a, float), (z, values, query))
    good = np.isfinite(z)
    z, values = z[good], values[good]
    order = np.argsort(z, kind='stable'); z, values = z[order], values[order]
    out = np.full(query.shape, np.nan)
    if not len(z): return out
    unique, first, counts = np.unique(z, return_index=True, return_counts=True)
    values = values[first]; values[counts != 1] = np.nan; z = unique
    right = np.searchsorted(z, query); b = np.clip(right, 0, len(z)-1); a = np.maximum(b-1, 0)
    exact = np.isfinite(query) & np.isclose(query, z[b], atol=1e-6, rtol=0)
    out[exact] = values[b[exact]]
    step = np.diff(z); gap = 5*np.median(step[step > 0]) if (step > 0).any() else 0
    valid = ~exact & np.isfinite(query) & (right > 0) & (right < len(z)) & ((z[b]-z[a]) <= gap)
    valid &= np.isfinite(values[a]) & np.isfinite(values[b])
    out[valid] = values[a[valid]] + (values[b[valid]]-values[a[valid]])*(query[valid]-z[a[valid]])/(z[b[valid]]-z[a[valid]])
    return out


def nearest_rows(dataset, xy, distance):
    rows = np.full(len(xy), -1, dtype=int); distances = np.full(len(xy), np.nan)
    valid = np.isfinite(xy).all(axis=1)
    if valid.any():
        d, r = dataset.tree('xy')[0].query(xy[valid], k=2)
        unique = (d[:, 1]-d[:, 0]) > np.maximum(1, d[:, 0])*1e-10
        positions = np.flatnonzero(valid); distances[positions] = d[:, 0]
        chosen = (d[:, 0] <= distance) & unique
        rows[positions[chosen]] = r[chosen, 0]
    return rows, distances


def read_log(well, ref, td=None):
    path = Path(ref['path']); raw = read_table(path, dtype={ref['well_column']: 'string'} if ref.get('well_column') else None)
    if ref.get('well_column'):
        raw = raw.loc[raw[ref['well_column']].astype('string').str.strip().eq(ref.get('well_value', well)).fillna(False)]
    if raw.empty:raise ValueError(ref['name']+' 没有该井的数据')
    if len(raw) > MAX_SAMPLES: raise ValueError('单条井曲线超过 50 万点，请先裁剪数据')
    if ref.get('axis_domain')=='time':
        if td is None:raise ValueError(ref['name']+' 为时间域曲线，请先关联时深关系')
        seconds=pd.to_numeric(raw['twt_ms'],errors='coerce').to_numpy(float)/1000*(.5 if td.config['time_convention']=='owt' else 1.)
        z=td.transform(seconds,input_convention=td.config['time_convention'])
    else:z = pd.to_numeric(raw[ref['depth_column']], errors='coerce').to_numpy(float)*unit_factor('Depth', ref.get('depth_unit', 'm'))
    x, unit = normalized(pd.to_numeric(raw[ref['column']], errors='coerce').to_numpy(float), ref.get('unit', ''))
    if ref.get('axis_domain')=='time':
        keep=np.isfinite(z)&(z>=0);z=z[keep];x=x[keep]
        if not len(z):raise ValueError(ref['name']+' 不在当前时深关系有效范围内')
    if not np.isfinite(z).all() or (z < 0).any() or pd.Series(z.round(6)).duplicated().any():
        raise ValueError(ref['name']+' 的深度无效或重复')
    order = np.argsort(z, kind='stable')
    return z[order], x[order], unit, dict(ref=deepcopy(ref), sha256=sha256_file(path))


def extract(request, progress=lambda message: None, *, session=None):
    from .seismic_browser import SeismicDataset
    sources = request['sources']; well_name = request['well']; mode = request.get('mode', 'nearest')
    if mode not in ('nearest', 'trajectory'): raise ValueError('未知提取方式')
    distance = float(request.get('max_distance', 25))
    if not np.isfinite(distance) or distance < 0: raise ValueError('最大匹配距离必须为非负有限数')
    if not 1 <= len(sources) <= 16: raise ValueError('请选择 1～16 个地震属性体')
    refs = request.get('curves', [])
    allow_time_only=request.get('allow_time_only',False)
    if not (0 if allow_time_only else 1) <= len(refs) <= 32: raise ValueError('请选择 1～32 条井曲线')
    result = dict(well=well_name, mode=mode, max_distance=distance, curves=[], statistics=[], warnings=[], settings=deepcopy(request))
    result['settings'].pop('output_file',None)
    result['settings'].pop('id',None)
    logs = {}; total_samples = 0
    # Every output time axis is TWT ms, independent of each file's convention.
    for number, source in enumerate(sources):
        config = source['config']; progress('正在提取 '+config.get('label', Path(config['path']).name))
        ds = session.dataset_for(config) if session else SeismicDataset(config)
        try:
            ds.check_fresh()
            if not ds.xy_available: raise ValueError('地震体缺少有效平面坐标，请核对道头与坐标单位')
            context = ds.well_context(); well = context.wells.get(well_name)
            if well is None: raise ValueError(well_name+' 缺少可用井口坐标或轨迹')
            td = context.time_depth(well)
            if td is None and (not allow_time_only or mode=='trajectory' or refs): raise ValueError(well_name+' 尚未应用时深关系，请先在井对象右键关联')
            td_provenance = dict(config=deepcopy(td.config)) if td else None
            if td and td.config['method']=='table':
                td_path=Path(td.config['table_file'])
                if not td_path.is_absolute():td_path=Path(config['project_path']).parent/td_path
                td_provenance['sha256']=sha256_file(td_path)
            convention = ds.config.get('time_convention', 'twt')
            def depths(time_ms):
                if td is None:return np.full(np.asarray(time_ms).shape,np.nan)
                seconds = np.asarray(time_ms)/1000.
                if convention != td.config['time_convention']: seconds *= 2 if td.config['time_convention']=='twt' else .5
                return td.transform(seconds, input_convention=td.config['time_convention'], valid_mask=np.isfinite(seconds))
            def twt(time_ms): return np.asarray(time_ms)*(2 if convention=='owt' else 1)
            if number == 0:
                for i, ref in enumerate(refs):
                    z, x, unit, provenance = read_log(well_name, ref, td)
                    total_samples += len(z)
                    if total_samples > MAX_TOTAL_SAMPLES: raise ValueError('本次对比超过 200 万采样点，请减少曲线数量或裁剪数据')
                    time = context.times(td, z)
                    logs[ref['name']] = (z, x, unit)
                    result['curves'].append(dict(name='井 · '+ref['name'], kind='well', key=ref['name'], unit=unit,
                        depth=serial(z), time=serial(twt(time)), values=serial(x), points=ref.get('role')=='measurement' or ref['name']=='Pp' and ref.get('role') not in ('derived','prediction'), provenance=provenance))
            if mode == 'nearest':
                if not well['head_explicit']:raise ValueError('井口最近道提取需要该井明确的井口坐标；也可改用沿井轨迹采样')
                r, d = nearest_rows(ds, np.asarray(well['head'])[None, :], distance)
                if r[0] < 0: raise ValueError('井口附近没有距离范围内的唯一最近道，请检查最大距离与坐标')
                row = int(r[0])
                if ds.ns > MAX_SAMPLES: raise ValueError('单道超过 50 万点，请先裁剪数据')
                time = ds.t0_ms + (ds.offsets[row]+np.arange(ds.ns))*ds.interval_ms
                values = session.trace(ds,row) if session else ds.values(row, slice(None)); rows = np.full(ds.ns, row); distances = np.full(ds.ns, d[0])
                z = depths(time)
            else:
                if well['trajectory'] is None: raise ValueError('沿井轨迹提取需要导入该井的井轨迹')
                if ds.nt > MAX_SAMPLES: raise ValueError('时间网格超过 50 万点，请先裁剪地震数据')
                time = ds.t0_ms + np.arange(ds.nt)*ds.interval_ms; z = depths(time)
                xy = interpolate_path(well['trajectory'], z)
                rows, distances = nearest_rows(ds, xy, distance)
                values = sample_well_pressure(SimpleNamespace(index=ds, values=ds.values), rows, time)
            total_samples += len(time)
            if total_samples > MAX_TOTAL_SAMPLES: raise ValueError('本次对比超过 200 万采样点，请减少地震属性数量或裁剪数据')
            if ds.result and source.get('unit',ds.unit)!='MPa':raise ValueError('已验证的压力成果固定使用 MPa，请勿修改源单位')
            values, unit = normalized(values, source.get('unit', ds.unit))
            if not np.isfinite(values).any(): raise ValueError('没有有效地震采样值，请检查轨迹范围、时深关系和匹配距离')
            label = f'地震 {number+1} · '+config.get('label', ds.label)
            valid_rows = np.maximum(rows, 0)
            provenance_config=deepcopy(config)
            provenance_config['well_library']=[w for w in provenance_config.get('well_library',[]) if w['name']==well_name]
            provenance_config['time_depth_relations']=[r for r in provenance_config.get('time_depth_relations',[]) if r['id']==well.get('time_depth_id')]
            curve = dict(name=label, key=str(number), kind='seismic', unit=unit, depth=serial(z), time=serial(twt(time)), values=serial(values), points=False,
                trace_index=serial(np.where(rows>=0,rows,np.nan)), inline=serial(np.where(rows>=0,ds.inline[valid_rows],np.nan)),
                crossline=serial(np.where(rows>=0,ds.crossline[valid_rows],np.nan)), distance=serial(distances),
                provenance=dict(source=provenance_config, source_stamp=ds.signature, time_depth=td_provenance, mode=mode,
                    spatial_assets=[dict(asset=deepcopy(asset),sha256=sha256_file(Path(asset['path']))) for asset in config.get('well_assets',[]) if asset['kind'] in ('coordinates','trajectory')]))
            result['curves'].append(curve)
            pair = source.get('pair', '')
            if pair:
                total_samples += len(logs.get(pair, ([],))[0])
                if total_samples > MAX_TOTAL_SAMPLES: raise ValueError('差值曲线使本次对比超过 200 万点，请减少配对数量')
                if pair not in logs: raise ValueError('配对井曲线未勾选：'+pair)
                lz, lx, lu = logs[pair]
                if not unit or lu != unit: raise ValueError(f'{label} 与 {pair} 单位不一致或未填写，不能计算差值')
                sampled = interpolate_valid(z, values, lz); delta = sampled-lx
                good = np.isfinite(delta); count = int(good.sum())
                stats = dict(seismic=label, well_curve=pair, unit=unit, count=count, mean=None, mae=None, rmse=None)
                if count: stats.update(mean=float(delta[good].mean()), mae=float(np.abs(delta[good]).mean()), rmse=float(np.sqrt(np.mean(delta[good]**2))))
                result['statistics'].append(stats)
                result['curves'].append(dict(name=f'差值 {number+1} · '+pair, kind='difference', key=str(number), unit=unit,
                    depth=serial(lz), time=serial(twt(context.times(td,lz))), values=serial(delta), points=False))
            result['warnings'].extend(context.warnings)
            missing = int((~np.isfinite(z)).sum())
            if missing: result['warnings'].append(f'{label}：{missing} 个采样点超出时深关系有效范围，深度域留空；时间域保留原道')
            if td is None:result['warnings'].append('尚未关联时深关系，已保留原始时间域井旁道；关联后可生成深度曲线。')
            ds.check_fresh()
        finally:
            if session is None:ds.close()
    return result


def export_frame(result):
    frames = []
    for c in result['curves']:
        frame = pd.DataFrame(dict(well=result['well'], curve=c['name'], kind=c['kind'], unit=c['unit'],
            depth_m=c['depth'], twt_ms=c['time'], value=c['values']))
        for field in ('trace_index','inline','crossline','distance'):
            frame[field] = c.get(field, np.nan)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def save_curves(result, directory, prefix, existing=()):
    """Save a new immutable extraction plus depth-based library references."""
    from uuid import uuid4
    from datetime import datetime, timezone
    if not prefix.strip():raise ValueError('请填写保存命名前缀')
    names = set(existing); pending = []; tables = []
    for c in result['curves']:
        if c['kind'] != 'seismic': continue
        name = prefix.strip()+' · '+c['name']
        if name in names: raise ValueError('曲线名已存在，请修改命名前缀：'+name)
        names.add(name)
        z = np.asarray(c['depth'],float); x = np.asarray(c['values'],float)
        time=np.asarray(c['time'],float)
        keep = np.isfinite(z) & (z >= 0)
        time_only=not (keep & np.isfinite(x)).any()
        if time_only:keep=np.isfinite(time)
        if not (keep & np.isfinite(x)).any():raise ValueError(c['name']+' 没有可保存的数据')
        table = pd.DataFrame(dict(Depth=z[keep], value=x[keep], twt_ms=time[keep]))
        if not time_only and table.Depth.round(6).duplicated().any():raise ValueError(c['name']+' 转换后深度重复，无法保存为井曲线')
        for field in ('trace_index','inline','crossline','distance'):table[field]=np.asarray(c[field],float)[keep]
        tables.append((table,c)); pending.append(dict(name=name,column='value',unit=c['unit'],role='derived',method='well_seismic',well_column='',depth_column='Depth',depth_unit='m',well_value=result['well'],rows=len(table),depth_min=None if time_only else float(table.Depth.min()),depth_max=None if time_only else float(table.Depth.max()),axis_domain='time' if time_only else 'depth'))
    if not pending: raise ValueError('没有地震提取曲线可保存')
    folder=Path(directory)/uuid4().hex;folder.mkdir(parents=True,exist_ok=False)
    metadata=deepcopy(result);metadata['saved_at']=datetime.now(timezone.utc).isoformat()
    for i,(ref,(table,curve)) in enumerate(zip(pending,tables)):
        path=folder/f'curve_{i+1}.csv';table.to_csv(path,index=False,encoding='utf-8-sig');ref.update(path=str(path),provenance=str(folder/'extraction.json'))
        raw=folder/f'raw_time_{i+1}.csv'
        pd.DataFrame(dict(twt_ms=curve['time'],value=curve['values'])).to_csv(raw,index=False,encoding='utf-8-sig')
        ref['raw_time_path']=str(raw)
    (folder/'extraction.json').write_text(json.dumps(metadata,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
    return pending, folder


def request_key(request):
    """Fingerprint inputs including assets/tables, but never scan amplitudes."""
    from .volume_reader import stamp
    import hashlib
    value=deepcopy(request);value.pop('output_file',None)
    value.pop('id',None)
    for source in value.get('sources',[]):
        config=source['config']
        config['well_library']=[dict(name=w['name'],time_depth_id=w.get('time_depth_id')) for w in config.get('well_library',[]) if w['name']==value.get('well')]
        identifiers={w.get('time_depth_id') for w in config['well_library']}
        config['time_depth_relations']=[r for r in config.get('time_depth_relations',[]) if r['id'] in identifiers]
    paths={}
    def visit(item, base=Path.cwd()):
        if isinstance(item,dict):
            if item.get('project_path'):base=Path(item['project_path']).parent
            for key,child in item.items():
                if key in ('path','table_file','raw_time_path') and isinstance(child,str) and child:
                    path=Path(child);path=path if path.is_absolute() else base/path
                    candidates=[path/'pressure.sgy',path/'validity.sgy',path/'result.json'] if path.is_dir() else [path]
                    for p in candidates:paths[str(p.resolve())]=stamp(p)
                elif isinstance(child,(dict,list)):visit(child,base)
        elif isinstance(item,list):
            for child in item:visit(child,base)
    visit(value)
    return hashlib.sha256(json.dumps([value,paths],sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def main():
    import sys
    import argparse
    for stream in (sys.stdin,sys.stdout,sys.stderr):
        if hasattr(stream,'reconfigure'):stream.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser();parser.add_argument('--serve',action='store_true');args=parser.parse_args()
    session=ExtractionSession();cache=OrderedDict();cache_bytes=0
    try:
        requests=(json.loads(line) for line in sys.stdin) if args.serve else [json.load(sys.stdin)]
        for request in requests:
            if request.get('command')=='close':break
            ident=request.get('id','')
            def event(kind,**values):print(json.dumps(dict(event=kind,id=ident,**values),ensure_ascii=False),flush=True)
            try:
                progress=lambda message:event('stage',message=message)
                if request.get('wells'):
                    result=batch_extract(request,progress,session)
                else:
                    key=request_key(request)
                    if key in cache:
                        payload=cache.pop(key);cache[key]=payload;result=json.loads(payload)
                        progress('使用已提取的井旁道缓存')
                    else:
                        result=extract(request,progress,session=session)
                        if request_key(request)!=key:raise ValueError('提取期间输入数据发生变化，请重新提取')
                        payload=json.dumps(result,ensure_ascii=False,allow_nan=False).encode('utf-8')
                        if len(payload)<=16*1024**2:
                            while cache and cache_bytes+len(payload)>16*1024**2:
                                _,old=cache.popitem(last=False);cache_bytes-=len(old)
                            cache[key]=payload;cache_bytes+=len(payload)
                Path(request['output_file']).write_text(json.dumps(result,ensure_ascii=False,allow_nan=False),encoding='utf-8')
                event('completed',path=request['output_file'])
            except Exception as exc:
                event('error',message=str(exc))
                if not args.serve:return 1
        return 0
    finally:session.close()


if __name__=='__main__':raise SystemExit(main())
