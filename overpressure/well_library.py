"""Well-centric curve references and depth-aligned, canonical training data."""
from copy import deepcopy
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from .config import UNITS,CANONICAL_UNITS,RESERVED_FEATURES,unit_factor,feature_units


def curve_key(column):
    from .well_io import ALIASES
    normalized=str(column).strip().lower()
    for name,aliases in ALIASES.items():
        if name!='well' and normalized in {a.lower() for a in aliases}:return name
    return str(column).strip()


def inspect_curve_file(
    path,
    *,
    well_column='',
    depth_column='Depth',
    depth_unit='m',
    forced_well='',
    definitions=None,
    default_units=None,
    logical_names=None,
    import_options=None,
    filter_forced_well=False,
    drop_invalid_depth=False,
    dedupe_depth=False,
    resample_step=None,
    resample_output_dir=None,
):
    from .data import read_table
    path=Path(path).resolve();raw=read_table(path,dtype={well_column:'string'} if well_column else None,import_options=import_options)
    if raw.empty:raise ValueError(f'{path.name}：文件没有数据')
    if depth_column not in raw:raise ValueError(f'{path.name}：缺少深度列 {depth_column}')
    names=raw[well_column].astype('string').str.strip() if well_column else pd.Series(forced_well or path.stem,index=raw.index,dtype='string')
    if forced_well:
        if well_column:
            if filter_forced_well:
                mask=names.eq(forced_well).fillna(False)
                if not mask.any():
                    available=', '.join(sorted(set(names.dropna().astype(str)))[:8])
                    raise ValueError(f'{path.name} 中未找到井 {forced_well}（文件包含：{available or "无"}）')
                raw=raw.loc[mask].reset_index(drop=True)
                names=pd.Series(forced_well,index=raw.index,dtype='string')
            elif set(names.dropna())!={forced_well}:
                raise ValueError(f'{path.name} 的井名与所选井 {forced_well} 不符；多井文件请勾选“仅筛选该井行”或在“井”根节点导入')
        names=pd.Series(forced_well,index=raw.index,dtype='string')
    if names.isna().any() or names.eq('').any():raise ValueError(f'{path.name}：存在空井名，请先补全')
    if definitions is None:
        definitions=[]
        for column in raw:
            if column in (well_column,depth_column) or not pd.to_numeric(raw[column],errors='coerce').notna().any():continue
            key=(logical_names or {}).get(column,curve_key(column));definitions.append(dict(column=str(column),name=key,unit=(default_units or CANONICAL_UNITS).get(key,'')))
    if any(d['column'] not in raw for d in definitions):raise ValueError('曲线列不存在，请重新选择')
    keys=[d['name'] for d in definitions]
    if len(set(keys))!=len(keys) or any(not isinstance(k,str) or not k.strip() or k in (RESERVED_FEATURES-{'Pp'})|{'Depth'} for k in keys):raise ValueError('曲线名称不能为空、重复或使用系统保留名称')
    base=dict(path=str(path),well_column=well_column,depth_column=depth_column,depth_unit=depth_unit)
    if import_options:
        base['import_options']=deepcopy(import_options)
    if drop_invalid_depth:
        base['drop_invalid_depth']=True
    if dedupe_depth:
        base['dedupe_depth']=True
    wells=[]
    do_resample = resample_step is not None and float(resample_step) > 0.0
    if do_resample:
        from .universal_table import resample_well_dataframe
        from .well_export import sanitize_filename
        res_dir = Path(resample_output_dir).resolve() if resample_output_dir else (path.parent / 'resampled_imports')
        res_dir.mkdir(parents=True, exist_ok=True)
    for name,group in raw.groupby(names,sort=False):
        depth=pd.to_numeric(group[depth_column],errors='coerce')*unit_factor('Depth',depth_unit)
        if drop_invalid_depth:
            valid_mask=np.isfinite(depth) & (depth>=0)
            group=group.loc[valid_mask]
            depth=depth.loc[valid_mask]
            if group.empty:
                raise ValueError(f'井 {name} 清理后没有有效深度行')
        if not np.isfinite(depth).all() or (depth<0).any():raise ValueError(f'井 {name} 的深度含无效值或负值')
        if depth.round(6).duplicated().any():
            if dedupe_depth:
                keep_mask=~depth.round(6).duplicated(keep='first')
                group=group.loc[keep_mask]
                depth=depth.loc[keep_mask]
            else:
                raise ValueError(f'井 {name} 存在重复深度，不能确定曲线对应关系（可在导入设置中勾选“自动去重重复深度”）')
        if do_resample:
            step_m = float(resample_step)
            sub_cols = list(dict.fromkeys([d['column'] for d in definitions]))
            work = pd.DataFrame({'Depth': depth.to_numpy(dtype=float)})
            for col in sub_cols:
                work[col] = pd.to_numeric(group[col], errors='coerce').to_numpy(dtype=float)
            resampled = resample_well_dataframe(work, 'Depth', step_m)
            resampled.insert(0, 'well', str(name))
            step_tag = f'{step_m:g}'.replace('.', 'p')
            out_csv = res_dir / f'{sanitize_filename(str(name))}_{sanitize_filename(path.stem)}_step{step_tag}m.csv'
            resampled.to_csv(out_csv, index=False, encoding='utf-8-sig')
            z_out = resampled['Depth'].to_numpy(dtype=float)
            ref = dict(
                path=str(out_csv),
                well_column='well',
                well_value=str(name),
                depth_column='Depth',
                depth_unit='m',
                rows=len(resampled),
                depth_min=float(z_out.min()),
                depth_max=float(z_out.max()),
                resampled_step_m=step_m,
                source_original=str(path),
            )
            curves = [dict(ref, name='Depth', column='Depth', unit='m')]
            curves.extend(dict(ref, **definition) for definition in definitions)
            wells.append(dict(name=str(name), curves=curves))
            continue
        ref=dict(base,well_value=str(name),rows=len(group),depth_min=float(depth.min()),depth_max=float(depth.max()))
        curves=[dict(ref,name='Depth',column=depth_column,unit=depth_unit)]
        curves.extend(dict(ref,**definition) for definition in definitions)
        wells.append(dict(name=str(name),curves=curves))
    return wells


def merge_wells(existing,incoming):
    result=deepcopy(existing);by_name={w['name']:w for w in result}
    for item in incoming:
        if item['name'] not in by_name:
            well=dict(name=item['name'],curves=[])
            for extra in ('wellhead','formations','notes','time_depth_id'):
                if extra in item:well[extra]=deepcopy(item[extra])
            result.append(well);by_name[item['name']]=well
        well=by_name[item['name']]
        for extra in ('wellhead','formations','notes','time_depth_id'):
            if extra in item and item[extra] is not None:
                well[extra]=deepcopy(item[extra])
        curves={c['name']:c for c in well['curves']}
        curves.update({c['name']:deepcopy(c) for c in item.get('curves',[]) if c['name']!='Depth' or 'Depth' not in curves});well['curves']=list(curves.values())
    return result


def _sample_continuous_feature(feature_series: pd.Series, target_depths: np.ndarray, max_gap_m: float = 0.0) -> np.ndarray:
    """Sample continuous log feature at sparse target depths via exact or bounded linear interpolation.

    Never extrapolates outside the valid feature depth range and never bridges NaN or large log gaps.
    """
    from .well_points import gap_limit
    fz = feature_series.index.to_numpy(dtype=float)
    fv = feature_series.to_numpy(dtype=float)
    order = np.argsort(fz, kind="stable")
    fz, fv = fz[order], fv[order]
    finite_z = np.isfinite(fz) & (fz >= 0)
    fz, fv = fz[finite_z], fv[finite_z]
    out = np.full(len(target_depths), np.nan, dtype=float)
    if len(fz) == 0 or len(target_depths) == 0:
        return out
    threshold = gap_limit(fz, float(max_gap_m or 0.0))
    tz = np.asarray(target_depths, dtype=float)
    right = np.searchsorted(fz, tz)
    r = np.clip(right, 0, len(fz) - 1)
    l = np.clip(right - 1, 0, len(fz) - 1)
    r_exact = np.abs(fz[r] - tz) <= 1e-6
    l_exact = np.abs(fz[l] - tz) <= 1e-6
    exact = r_exact | l_exact
    exact_nodes = np.where(r_exact, r, l)
    out[exact] = fv[exact_nodes[exact]]
    inside = (~exact) & (right > 0) & (right < len(fz))
    if np.any(inside):
        a = l[inside]
        b = r[inside]
        dz = fz[b] - fz[a]
        good = np.isfinite(fv[a]) & np.isfinite(fv[b]) & (dz > 0) & (dz <= threshold)
        idx = np.flatnonzero(inside)[good]
        a_g, b_g = a[good], b[good]
        out[idx] = fv[a_g] + (fv[b_g] - fv[a_g]) * (tz[idx] - fz[a_g]) / (fz[b_g] - fz[a_g])
    return out


def read_library_frame(project,names,features,target='Pp',*,require_labels=True,expected_units=None,expected_target_unit=None,target_alignment='exact',target_max_gap_m=0.0):
    """Use exact depth matches (1 µm rounding), without implicit interpolation."""
    from .data import read_table,sha256_file
    wells={w['name']:w for w in project.settings.get('project_data',{}).get('wells',[])}
    if not names:raise ValueError('请在训练设置中至少选择一口井')
    tables={};sources={};frames=[];units=expected_units or feature_units(project.settings,features)
    resolved_target_unit=expected_target_unit
    if resolved_target_unit is None:
        cfg_units=project.settings.get('data',{}).get('feature_units',{})
        if target in UNITS:resolved_target_unit=CANONICAL_UNITS[target]
        elif cfg_units.get(target,'') in UNITS['Pp']:resolved_target_unit=CANONICAL_UNITS['Pp']
        elif target in cfg_units:resolved_target_unit=str(cfg_units.get(target,'') or '').strip()
    def read_curve(ref,name,as_target=False):
        nonlocal resolved_target_unit
        if ref.get('role')=='prediction':raise ValueError(f'曲线 {name} 为模型预测结果，不能作为训练输入特征或标签（防止数据泄露）。')
        if ref.get('axis_domain')=='time':raise ValueError(f'曲线 {name} 仍为时间域；请应用时深关系后重新提取深度曲线再用于训练。')
        path=project.resolve(ref['path']);key=str(path)
        cache_key=(key,json.dumps(ref.get('import_options') or {},sort_keys=True,ensure_ascii=False))
        if cache_key not in tables:
            tables[cache_key]=read_table(path,dtype={ref['well_column']:'string'} if ref.get('well_column') else None,import_options=ref.get('import_options'))
            sources[key]=dict(path=key,sha256=sha256_file(path),rows=len(tables[cache_key]))
        raw=tables[cache_key];rows=np.arange(len(raw))+2
        if ref.get('well_column'):
            mask=raw[ref['well_column']].astype('string').str.strip().eq(ref['well_value']).fillna(False).to_numpy()
            rows=rows[mask];raw=raw.loc[mask]
        depth=pd.to_numeric(raw[ref['depth_column']],errors='coerce').to_numpy(dtype=float)*unit_factor('Depth',ref['depth_unit'])
        if ref.get('drop_invalid_depth'):
            valid_mask=np.isfinite(depth) & (depth>=0)
            raw=raw.loc[valid_mask];rows=rows[valid_mask];depth=depth[valid_mask]
        if ref.get('dedupe_depth') and pd.Series(depth.round(6)).duplicated().any():
            keep_mask=~pd.Series(depth.round(6)).duplicated(keep='first').to_numpy()
            raw=raw.loc[keep_mask];rows=rows[keep_mask];depth=depth[keep_mask]
        if not np.isfinite(depth).all() or (depth<0).any() or pd.Series(depth.round(6)).duplicated().any():raise ValueError(f'{ref["well_value"]}：曲线 {name} 的深度无效或重复')
        values=depth if name=='Depth' and not as_target else pd.to_numeric(raw[ref['column']],errors='coerce').to_numpy(dtype=float)
        ref_unit=str(ref.get('unit','') or '').strip()
        if as_target:
            if name in UNITS and name!='Depth':
                values=values*unit_factor(name,ref_unit)
            elif ref_unit in UNITS['Pp']:
                values=values*unit_factor('Pp',ref_unit)
            else:
                if resolved_target_unit is None:
                    resolved_target_unit=ref_unit
                elif ref_unit!=resolved_target_unit:
                    raise ValueError(f'{ref["well_value"]}：目标曲线 {name} 单位 {ref_unit or "（无单位）"} 与模型/其他井单位 {resolved_target_unit or "（无单位）"} 不一致')
        elif name in UNITS and name!='Depth':values=values*unit_factor(name,ref_unit)
        elif name!='Depth' and ref_unit!=units.get(name,''):raise ValueError(f'{ref["well_value"]}：{name} 单位 {ref_unit} 与模型/所选曲线单位 {units.get(name, "")} 不一致')
        return pd.Series(values,index=depth.round(6)),pd.Series(rows,index=depth.round(6)),key
    for name in names:
        if name not in wells:raise ValueError(f'井库中不存在井 {name}')
        curves={c['name']:c for c in wells[name]['curves']}
        needed=set(features)|{'Depth'}|({target} if require_labels else set())
        missing=needed-set(curves)
        if missing:raise ValueError(f'井 {name} 缺少曲线：{", ".join(sorted(missing))}；请导入曲线或取消选择该井')
        if require_labels and target_alignment == 'sparse_linear' and target in curves:
            t_series, t_rows, t_path = read_curve(curves[target], target, True)
            t_vals = t_series.to_numpy(dtype=float)
            valid_t = np.isfinite(t_vals)
            t_series = t_series.loc[valid_t]
            t_rows = t_rows.loc[valid_t]
            tz = t_series.index.to_numpy(dtype=float)
            frame = pd.DataFrame({'Depth': tz, 'source_file': t_path, 'source_file_row': t_rows.to_numpy()})
            for key in features:
                if key == 'Depth':
                    continue
                f_series = read_curve(curves[key], key)[0]
                frame[key] = _sample_continuous_feature(f_series, tz, max_gap_m=target_max_gap_m)
            frame['Pp'] = t_series.to_numpy(dtype=float)
            frame['well'] = name
            frames.append(frame.reset_index(drop=True))
        else:
            anchor=next((k for k in features if k!='Depth'),'Depth')
            values,rows,path=read_curve(curves[anchor],anchor)
            frame=pd.DataFrame(index=values.index);frame['Depth']=frame.index.to_numpy(dtype=float)
            frame['source_file']=path;frame['source_file_row']=rows
            for key in features:
                if key=='Depth':continue
                frame[key]=read_curve(curves[key],key)[0].reindex(frame.index)
            frame['Pp']=read_curve(curves[target],target,True)[0].reindex(frame.index) if target in curves else np.nan
            frame['well']=name;frames.append(frame.reset_index(drop=True))
    result=pd.concat(frames,ignore_index=True);result['source_row']=np.arange(len(result))+2
    provenance=list(sources.values());digest=hashlib.sha256(json.dumps(dict(sources=provenance,wells=[wells[n] for n in names],features=list(features),target=target,target_alignment=target_alignment,target_max_gap_m=float(target_max_gap_m or 0.0)),sort_keys=True,ensure_ascii=False).encode('utf-8')).hexdigest()
    return result,provenance,digest


def read_library_target_points(project, names, target, *, expected_target_unit=None):
    """Read raw (well, Depth, Pp) reference points for a named target curve without reindexing to log grid."""
    from .data import read_table, sha256_file
    tables = {}; frames = []; sources = []
    for well in project.settings.get('project_data', {}).get('wells', []):
        if well['name'] not in names:
            continue
        ref = next((c for c in well['curves'] if c['name'] == target and c.get('role') != 'prediction'), None)
        if ref is None or ref.get('axis_domain') == 'time':
            continue
        path = project.resolve(ref['path']); key = str(path)
        cache_key = (key, json.dumps(ref.get('import_options') or {}, sort_keys=True, ensure_ascii=False))
        if cache_key not in tables:
            tables[cache_key] = read_table(path, dtype={ref['well_column']: 'string'} if ref.get('well_column') else None, import_options=ref.get('import_options'))
            sources.append(dict(path=key, sha256=sha256_file(path)))
        raw = tables[cache_key]; rows = np.arange(len(raw)) + 2
        if ref.get('well_column'):
            mask = raw[ref['well_column']].astype('string').str.strip().eq(ref.get('well_value', well['name'])).fillna(False).to_numpy()
            raw = raw.loc[mask]; rows = rows[mask]
        z = pd.to_numeric(raw[ref['depth_column']], errors='coerce').to_numpy(dtype=float) * unit_factor('Depth', ref['depth_unit'])
        v = pd.to_numeric(raw[ref['column']], errors='coerce').to_numpy(dtype=float)
        ref_unit = str(ref.get('unit', '') or '').strip()
        if target in UNITS and target != 'Depth':
            v = v * unit_factor(target, ref_unit)
        elif ref_unit in UNITS['Pp']:
            v = v * unit_factor('Pp', ref_unit)
        elif expected_target_unit is not None and ref_unit != expected_target_unit:
            raise ValueError(f'{well["name"]}：参考曲线 {target} 单位 {ref_unit or "（无单位）"} 与模型单位 {expected_target_unit or "（无单位）"} 不一致')
        valid = np.isfinite(z) & (z >= 0) & np.isfinite(v)
        if np.any(valid):
            frames.append(pd.DataFrame(dict(well=well['name'], Depth=z[valid], Pp=v[valid], source_file=key, source_file_row=rows[valid])))
    frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=['well', 'Depth', 'Pp', 'source_file', 'source_file_row'])
    frame['source_row'] = np.arange(len(frame)) + 2
    frame.attrs['source_sha256'] = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    return frame

def read_library_measurements(project,names):
    from .data import read_table,sha256_file
    tables={};frames=[];sources=[]
    for well in project.settings.get('project_data',{}).get('wells',[]):
        if well['name'] not in names:continue
        for ref in well['curves']:
            if ref.get('role')!='measurement':continue
            path=project.resolve(ref['path']);key=str(path)
            cache_key=(key,json.dumps(ref.get('import_options') or {},sort_keys=True,ensure_ascii=False))
            if cache_key not in tables:
                tables[cache_key]=read_table(path,dtype={ref['well_column']:'string'} if ref.get('well_column') else None,import_options=ref.get('import_options'))
                sources.append(dict(path=key,sha256=sha256_file(path)))
            raw=tables[cache_key];rows=np.arange(len(raw))+2
            if ref.get('well_column'):
                mask=raw[ref['well_column']].astype('string').str.strip().eq(well['name']).fillna(False).to_numpy();raw=raw.loc[mask];rows=rows[mask]
            frames.append(pd.DataFrame(dict(well=well['name'],Depth=pd.to_numeric(raw[ref['depth_column']],errors='coerce').to_numpy()*unit_factor('Depth',ref['depth_unit']),Pp=pd.to_numeric(raw[ref['column']],errors='coerce').to_numpy()*unit_factor('Pp',ref['unit']),source_file=key,source_file_row=rows)))
    frame=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(columns=['well','Depth','Pp','source_file','source_file_row'])
    frame['source_row']=np.arange(len(frame))+2
    frame.attrs['source_sha256']=hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest();return frame
