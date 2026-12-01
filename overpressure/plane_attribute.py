"""Extract immutable, full-resolution planar attributes with bounded trace reads."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
import hashlib
import json
import math
import shutil
import shutil
import sys

import numpy as np

from .jobs import check_cancel, save_json,checked_sha256
from .volume_reader import stamp

STATISTICS={'mean':'均值','rms':'均方根','min':'最小值','max':'最大值','absmax':'绝对值最大样点'}
ARRAYS=('inline','crossline','x','y','trace_index')


def preview_indices(inline,crossline,limit=50000):
    n=len(inline)
    if n<=limit:return np.arange(n,dtype=np.int64)
    ils=np.unique(inline);xls=np.unique(crossline)
    if len(ils)*len(xls)<=4*n:
        factor=math.sqrt(len(ils)*len(xls)/limit)
        si=max(1,int(math.ceil(factor)));sx=si
        while math.ceil(len(ils)/si)*math.ceil(len(xls)/sx)>limit:
            if len(ils)/si>len(xls)/sx:si+=1
            else:sx+=1
        selected=np.flatnonzero(np.isin(inline,ils[::si])&np.isin(crossline,xls[::sx]))
        if len(selected)>=min(limit,n)*.1:return selected
    return np.linspace(0,n-1,limit,dtype=np.int64)


def spatial_signature(ds):
    """Chunked geometry digest; amplitude and time convention are irrelevant."""
    if hasattr(ds,'_spatial_signature'):return ds._spatial_signature
    digest=hashlib.sha256()
    for array in (ds.inline,ds.crossline,ds.x,ds.y,ds.coordinate_units):
        for start in range(0,len(array),262144):
            digest.update(np.asarray(array[start:start+262144],dtype='<f8').tobytes())
    ds._spatial_signature=digest.hexdigest()
    return ds._spatial_signature


def horizon_names(config):
    from .horizon_io import read_horizon_table
    raw=read_horizon_table(config['path'],config.get('text_options'))
    column=config['columns'].get('name')
    names=raw[column].astype('string').fillna('未命名层位').str.strip().replace('','未命名层位').unique().tolist() if column else [config.get('default_name','Horizon 1')]
    if len(names)>64:raise ValueError('层位名称超过 64 个，请先拆分层位文件')
    return [str(name) for name in names if name not in config.get('excluded_layers',[])]


def horizon_times(ds,config,name):
    from .horizon_io import read_horizon_table
    from .horizons import map_horizon
    raw=read_horizon_table(config['path'],config.get('text_options'))
    column=config['columns'].get('name')
    if column and name:
        selected=raw[column].astype('string').fillna('未命名层位').str.strip().replace('','未命名层位').eq(name).to_numpy()
        source_rows=np.asarray(raw.attrs.get('source_rows',np.arange(len(raw))+2))[selected]
        raw=raw.loc[selected].copy();raw.attrs['source_rows']=source_rows
    index=SimpleNamespace(inline=ds.inline,crossline=ds.crossline,x=ds.x,y=ds.y,
                          coordinate_units=ds.coordinate_units,time_convention=ds.config.get('time_convention','twt'),
                          t0_ms=ds.t0_ms,interval_ms=ds.interval_ms,offsets=ds.offsets,ns=ds.ns)
    names,times,_=map_horizon(raw,index,config)
    if not name and len(names)!=1:raise ValueError('请明确选择层位名称')
    name=name or names[0]
    if name not in names:raise ValueError('所选层位名称不存在：'+name)
    return times[names.index(name)],name


def sampled_value(data,first,position,ns):
    if not np.isfinite(position) or position < -1e-7 or position > ns-1+1e-7:return np.nan,0
    position=float(np.clip(position,0,ns-1));a=int(math.floor(position));fraction=position-a
    if fraction<1e-7:return float(data[a-first]),int(np.isfinite(data[a-first]))
    if 1-fraction<1e-7:return float(data[a+1-first]),int(np.isfinite(data[a+1-first]))
    b=min(a+1,ns-1);left,right=float(data[a-first]),float(data[b-first])
    if not np.isfinite([left,right]).all():return np.nan,0
    return left+(right-left)*fraction,2


def window_value(data,first,position,ns,half_width,statistic,fraction):
    low=int(math.ceil(position-half_width-1e-7));high=int(math.floor(position+half_width+1e-7))
    expected=high-low+1
    if expected<=0:return np.nan,0
    a=max(0,low);b=min(ns-1,high)
    if a>b:return np.nan,0
    values=np.asarray(data[a-first:b-first+1],dtype=float);values=values[np.isfinite(values)]
    count=len(values)
    if not count or count/expected+1e-12<fraction:return np.nan,count
    if statistic=='mean':value=values.mean()
    elif statistic=='rms':value=np.sqrt(np.mean(values*values))
    elif statistic=='min':value=values.min()
    elif statistic=='max':value=values.max()
    else:value=values[np.argmax(np.abs(values))]
    return float(value),count


def trace_planes(data,first,positions,ns,width,half,statistic,fraction):
    """Vectorize common batch operations while keeping one trace in memory."""
    if len(positions)==1:
        value,count=sampled_value(data,first,positions[0],ns) if width==0 else window_value(data,first,positions[0],ns,half,statistic,fraction)
        return np.array([value]),np.array([count],dtype=np.uint32)
    if width==0:
        rounded=np.rint(positions);p=np.where(np.abs(positions-rounded)<1e-7,rounded,positions)
        a=np.floor(p).astype(np.int64);b=np.ceil(p).astype(np.int64)
        left=np.asarray(data[np.clip(a-first,0,len(data)-1)],dtype=float);right=np.asarray(data[np.clip(b-first,0,len(data)-1)],dtype=float)
        valid=(p>=0)&(p<=ns-1)&np.isfinite(left)&np.isfinite(right)
        values=np.where(valid,left+(right-left)*(p-a),np.nan)
        return values,np.where(valid,np.where(a==b,1,2),0).astype(np.uint32)
    low=np.ceil(positions-half-1e-7).astype(np.int64);high=np.floor(positions+half+1e-7).astype(np.int64)
    expected=high-low+1;steps=max(1,int(expected.max()));batch=max(1,262144//steps)
    output=np.full(len(positions),np.nan);counts=np.zeros(len(positions),dtype=np.uint32)
    # Independent reductions prevent an unrelated large sample from destroying
    # precision in subsequent windows through prefix-sum subtraction.
    for start in range(0,len(positions),batch):
        stop=min(start+batch,len(positions));rows=low[start:stop,None]+np.arange(steps)[None,:]
        inside=(rows>=0)&(rows<ns)&(rows<=high[start:stop,None])&(rows>=first)&(rows<first+len(data))
        values=np.asarray(data[np.clip(rows-first,0,len(data)-1)],dtype=float);finite=inside&np.isfinite(values)
        count=finite.sum(axis=1);counts[start:stop]=count
        valid=(expected[start:stop]>0)&(count>0)&(count/np.maximum(expected[start:stop],1)+1e-12>=fraction)
        if statistic in ('mean','rms'):
            data_values=values*values if statistic=='rms' else values
            result=np.where(finite,data_values,0).sum(axis=1)/np.maximum(count,1)
            if statistic=='rms':result=np.sqrt(result)
        elif statistic=='min':result=np.where(finite,values,np.inf).min(axis=1)
        elif statistic=='max':result=np.where(finite,values,-np.inf).max(axis=1)
        else:
            selected=np.where(finite,np.abs(values),-np.inf).argmax(axis=1);result=values[np.arange(len(values)),selected]
        output[start:stop]=np.where(valid,result,np.nan)
    return output,counts


def extract_planes(request,progress=lambda message:None):
    from .seismic_browser import SeismicDataset
    from .well_seismic import normalized
    config=deepcopy({key:value for key,value in request['source'].items() if key in ('path','headers','label','unit','time_convention','positive_only','crs','geometry_cache_root','preflight')});name=str(request.get('name','')).strip()
    if not name:raise ValueError('请填写平面成果名称')
    mode=request.get('mode','time');statistic=request.get('statistic','mean')
    count=request.get('count',1);width=float(request.get('window_ms',0));fraction=float(request.get('min_valid_fraction',1))
    start=float(request.get('start_shift_ms',0));step=float(request.get('increment_ms',1));time=float(request.get('time_ms',0))
    if mode not in ('time','horizon') or statistic not in STATISTICS:raise ValueError('平面类型或统计方式无效')
    if isinstance(count,bool) or not isinstance(count,int) or not 1<=count<=256:raise ValueError('平面数量必须为 1～256')
    if not np.isfinite([width,fraction,start,step,time]).all() or not 0<=width<=50 or not 0<fraction<=1:raise ValueError('时间窗必须为 0～50 ms；有效比例必须大于 0 且不超过 1')
    if count>1 and step==0:raise ValueError('批量提取时平面间隔不能为 0')
    cancel=request.get('cancel_file');check_cancel(cancel)
    progress('正在复用地震几何索引，准备平面提取')
    ds=SeismicDataset(config);outputs=[];maps=[]
    config['path']=str(ds.source)
    batch=Path(request['output_dir'])/uuid4().hex
    try:
        batch.mkdir(parents=True,exist_ok=False)
        ds.check_fresh();indices=np.arange(len(ds.inline),dtype=np.int64)
        bounds=request.get('line_range')
        if bounds is not None:
            if len(bounds)!=4 or any(isinstance(v,bool) or not isinstance(v,int) for v in bounds) or bounds[0]>bounds[1] or bounds[2]>bounds[3]:raise ValueError('Inline/Crossline 范围无效')
            indices=np.flatnonzero((ds.inline>=bounds[0])&(ds.inline<=bounds[1])&(ds.crossline>=bounds[2])&(ds.crossline<=bounds[3]))
        if not len(indices):raise ValueError('所选范围内没有实际地震道')
        needed=len(indices)*(8*count+40)+64*1024**2
        if shutil.disk_usage(batch).free<needed:raise ValueError(f'成果磁盘空间不足，至少需要约 {needed/1024**3:.2f} GB')
        needed=len(indices)*(16*count+32)+64*1024**2
        if shutil.disk_usage(batch).free<needed:raise ValueError(f'平面成果磁盘空间不足，至少需要约 {needed/1024**3:.2f} GB')
        horizon_stamp=None;horizon_config=None;horizon_name=''
        if mode=='horizon':
            horizon_config=deepcopy(request['horizon']);horizon_stamp=stamp(horizon_config['path'])
            progress('正在匹配所选层位；未匹配位置保持空值')
            times,horizon_name=horizon_times(ds,horizon_config,request.get('horizon_name',''))
            times=times[indices]
        else:times=np.full(len(indices),time,dtype=float)
        factor_values,unit=normalized([1.],request.get('unit',ds.unit));factor=float(factor_values[0])
        shifts=start+np.arange(count)*step
        geometry=batch/'geometry';geometry.mkdir()
        display_rows=preview_indices(ds.inline[indices],ds.crossline[indices])
        for field in ARRAYS:
            values=indices if field=='trace_index' else getattr(ds,field)[indices]
            np.save(geometry/(field+'.npy'),values,allow_pickle=False)
        np.save(geometry/'base_time_ms.npy',times,allow_pickle=False)
        np.save(geometry/'preview_indices.npy',display_rows,allow_pickle=False)
        geometry_stamps={field:stamp(geometry/(field+'.npy')) for field in (*ARRAYS,'base_time_ms','preview_indices')}
        geometry_hashes={field:checked_sha256(geometry/(field+'.npy'),cancel) for field in geometry_stamps}
        signature=spatial_signature(ds)
        for number,shift in enumerate(shifts):
            check_cancel(cancel)
            folder=batch/f'plane_{number+1:03d}';folder.mkdir()
            check_cancel(cancel)
            data=np.lib.format.open_memmap(folder/'values.npy',mode='w+',dtype='float32',shape=(len(indices),))
            sample_count=np.lib.format.open_memmap(folder/'sample_count.npy',mode='w+',dtype='uint32',shape=(len(indices),))
            maps.append((data,sample_count));outputs.append(folder)
        valid_counts=[0]*count;minimum=[np.inf]*count;maximum=[-np.inf]*count
        half=width/(2*ds.interval_ms)
        block_rows=max(1,min(4096,262144//count));last_flush=0
        for start_row in range(0,len(indices),block_rows):
            check_cancel(cancel);stop=min(len(indices),start_row+block_rows)
            progress(f'正在提取平面：{start_row:,}/{len(indices):,} 道')
            block_values=np.full((stop-start_row,count),np.nan,dtype=np.float32);block_counts=np.zeros(block_values.shape,dtype=np.uint32)
            for local,source_row in enumerate(indices[start_row:stop]):
                if local%256==0:check_cancel(cancel)
                output_row=start_row+local
                if not np.isfinite(times[output_row]):continue
                positions=(times[output_row]+shifts-ds.t0_ms)/ds.interval_ms-ds.offsets[source_row]
                first=max(0,int(np.floor(positions.min()-half)));last=min(ds.ns-1,int(np.ceil(positions.max()+half)))
                if first>last:continue
                trace=ds.values(int(source_row),slice(first,last+1))
                values,samples=trace_planes(trace,first,positions,ds.ns,width,half,statistic,fraction);values*=factor
                values[~np.isfinite(values)|(np.abs(values)>np.finfo('float32').max)]=np.nan
                block_values[local]=values;block_counts[local]=samples
            finite=np.isfinite(block_values)
            for number,arrays in enumerate(maps):
                arrays[0][start_row:stop]=block_values[:,number];arrays[1][start_row:stop]=block_counts[:,number]
                good=block_values[:,number][finite[:,number]];valid_counts[number]+=len(good)
                if len(good):minimum[number]=min(minimum[number],float(good.min()));maximum[number]=max(maximum[number],float(good.max()))
            if stop-last_flush>=65536:
                for arrays in maps:
                    for array in arrays:array.flush()
                last_flush=stop
        ds.check_fresh();check_cancel(cancel)
        if horizon_stamp is not None and stamp(horizon_config['path'])!=horizon_stamp:raise ValueError('提取期间层位文件发生变化，请重新提取')
        records=[]
        progress('正在校验并保存平面成果')
        for number,(folder,arrays,shift) in enumerate(zip(outputs,maps,shifts)):
            for array in arrays:array.flush();array._mmap.close()
            label=name if count==1 else f'{name} · {number+1:03d} ({shift:+g} ms)'
            metadata=dict(schema_version=1,artifact='plane_attribute',status='completed',name=label,unit=unit,points=len(indices),valid_points=valid_counts[number],
                          geometry='../geometry',geometry_stamps=geometry_stamps,geometry_hashes=geometry_hashes,spatial_signature=signature,xy_available=bool(ds.xy_available),coordinate_reference=config.get('crs','project_coordinates'),
                          files={filename:stamp(folder/filename) for filename in ('values.npy','sample_count.npy')},
                          file_hashes={filename:checked_sha256(folder/filename,cancel) for filename in ('values.npy','sample_count.npy')},
                          value_range=[minimum[number],maximum[number]] if valid_counts[number] else None,
                          source=config,source_unit=request.get('unit',ds.unit),unit_conversion_factor=factor,source_stamp=ds.signature,parameters=dict(mode=mode,time_ms=time if mode=='time' else None,horizon=horizon_config,horizon_name=horizon_name,
                              horizon_stamp=horizon_stamp,start_shift_ms=float(shift),window_ms=width,statistic='sample' if width==0 else statistic,min_valid_fraction=fraction,line_range=bounds,
                              time_unit='ms',time_convention=ds.config.get('time_convention','twt'),sampling='linear between adjacent finite samples; no extrapolation' if width==0 else 'native samples inside centered inclusive window'),null_value='NaN')
            save_json(folder/'plane.json',metadata);records.append(dict(id=uuid4().hex,path=str(folder),name=label,unit=unit,valid_points=valid_counts[number]))
        save_json(batch/'extraction.json',dict(status='completed',planes=records))
        return records
    finally:
        for arrays in maps:
            for array in arrays:array._mmap.close()
        ds.close()


def verify_saved_file(path,expected,digest=None):
    actual=stamp(path)
    if actual!=expected and (not digest or checked_sha256(path)!=digest):raise ValueError('平面成果文件发生变化，请重新提取：'+path.name)
    return actual


def load_preview(folder,limit=50000):
    folder=Path(folder).resolve();meta=json.loads((folder/'plane.json').read_text(encoding='utf-8'))
    if meta.get('schema_version')!=1 or meta.get('artifact')!='plane_attribute' or meta.get('status')!='completed':raise ValueError('不是已完成的平面属性成果')
    if not 1<=limit<=50000:raise ValueError('预览点数上限无效')
    geometry=(folder/meta['geometry']).resolve()
    if geometry!=folder.parent/'geometry':raise ValueError('平面几何目录无效')
    data={};rows=np.linspace(0,meta['points']-1,min(limit,meta['points']),dtype=int)
    if 'preview_indices' in meta['geometry_stamps']:
        path=geometry/'preview_indices.npy'
        verify_saved_file(path,meta['geometry_stamps']['preview_indices'],meta.get('geometry_hashes',{}).get('preview_indices'))
        rows=np.load(path,allow_pickle=False)
        if rows.ndim!=1 or len(rows)>50000 or (rows<0).any() or (rows>=meta['points']).any():raise ValueError('平面预览索引无效')
        if len(rows)>limit:rows=rows[np.linspace(0,len(rows)-1,limit,dtype=int)]
    for field in (*ARRAYS,'values'):
        path=folder/'values.npy' if field=='values' else geometry/(field+'.npy')
        expected=meta['files']['values.npy'] if field=='values' else meta['geometry_stamps'][field]
        digest=meta.get('file_hashes',{}).get('values.npy') if field=='values' else meta.get('geometry_hashes',{}).get(field)
        actual=verify_saved_file(path,expected,digest)
        if field=='values':meta['_display_value_stamp']=actual
        array=np.load(path,mmap_mode='r',allow_pickle=False)
        try:
            if array.shape!=(meta['points'],):raise ValueError('平面数组结构不一致')
            data[field]=array[rows].copy()
        finally:array._mmap.close()
    return meta,data


def export_csv(folder,target,cancel=None,progress=lambda message:None):
    import pandas as pd
    folder=Path(folder).resolve();meta,_=load_preview(folder,1);geometry=folder.parent/'geometry';arrays={}
    target=Path(target);partial=target.with_name(target.name+'.'+uuid4().hex+'.partial')
    if target.suffix.lower()!='.csv':raise ValueError('导出文件必须使用 .csv 扩展名')
    protected=[meta['source']['path']]
    if meta['parameters'].get('horizon'):protected.append(meta['parameters']['horizon']['path'])
    if any(str(Path(path).resolve()).casefold()==str(target.resolve()).casefold() for path in protected):raise ValueError('导出不能覆盖源数据或层位文件')
    try:
        base_time='base_time_ms' if 'base_time_ms' in meta['geometry_stamps'] else 'time_ms'
        for field in (*ARRAYS,'values',base_time,'sample_count'):
            geometric=field in (*ARRAYS,'base_time_ms')
            path=(geometry if geometric else folder)/(field+'.npy')
            expected=meta['geometry_stamps'][field] if geometric else meta['files'][field+'.npy']
            digest=meta.get('geometry_hashes',{}).get(field) if geometric else meta.get('file_hashes',{}).get(field+'.npy')
            verify_saved_file(path,expected,digest)
            arrays[field]=np.load(path,mmap_mode='r',allow_pickle=False)
            if arrays[field].shape!=(meta['points'],):raise ValueError('平面数组结构不一致')
        with partial.open('w',encoding='utf-8-sig',newline='') as output:
            for start in range(0,meta['points'],65536):
                check_cancel(cancel);stop=min(start+65536,meta['points'])
                frame=pd.DataFrame({field:array[start:stop] for field,array in arrays.items()})
                if base_time=='base_time_ms':frame['time_ms']=frame.pop('base_time_ms')+meta['parameters']['start_shift_ms']
                frame['unit']=meta['unit'];frame['time_convention']=meta['parameters']['time_convention']
                frame.to_csv(output,index=False,header=start==0,float_format='%.17g')
                progress(f'导出平面数据：{stop:,}/{meta["points"]:,} 道')
        check_cancel(cancel);partial.replace(target);return str(target)
    finally:
        for array in arrays.values():array._mmap.close()
        if partial.exists():partial.unlink()


def main():
    for stream in (sys.stdin,sys.stdout,sys.stderr):
        if hasattr(stream,'reconfigure'):stream.reconfigure(encoding='utf-8',errors='replace')
    try:
        request=json.load(sys.stdin)
        def progress(message):print(json.dumps(dict(event='stage',message=message),ensure_ascii=False),flush=True)
        if request.get('operation')=='horizon_names':value=dict(names=horizon_names(request['horizon']))
        elif request.get('operation')=='export':value=dict(csv=export_csv(request['plane_path'],request['target'],request.get('cancel_file'),progress))
        else:value=dict(planes=extract_planes(request,progress))
        save_json(request['output_file'],value)
        print(json.dumps(dict(event='completed',path=request['output_file']),ensure_ascii=False),flush=True);return 0
    except Exception as exc:
        print(json.dumps(dict(event='error',message=str(exc)),ensure_ascii=False),flush=True);return 1


if __name__=='__main__':raise SystemExit(main())
