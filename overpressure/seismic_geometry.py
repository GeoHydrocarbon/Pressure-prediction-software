"""Read line extents without loading traces, models or time-depth settings."""
import json
from pathlib import Path
import sys
import numpy as np
from .segy_limits import SeismicCheckError


def preview_segy(config):
    """Validate a user-selected header mapping without reading trace amplitudes."""
    from .seismic_browser import SeismicDataset
    path=Path(config['path']).resolve();result=dict(passed=False)
    try:
        before=path.stat()
        dataset=SeismicDataset(config)
        try:
            result.update(dataset.metadata(),duplicate_pairs=0)
            result.update(inline=result['inline_range'],crossline=result['crossline_range'])
        finally:dataset.close()
        after=path.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
            raise ValueError('预检期间文件发生变化，请重新预检')
        result.update(passed=True,stamp=dict(size=after.st_size,mtime_ns=after.st_mtime_ns))
    except SeismicCheckError as exc:
        result.update(exc.details,error=str(exc),error_code=exc.code,advice=exc.advice)
    except MemoryError:
        result.update(error='建立道头索引时内存不足',error_code='memory',advice='请释放内存或裁剪范围、分卷后导入。无需为内存不足修改道头。')
    except OSError as exc:result.update(error=str(exc),error_code='file',advice='请检查文件路径、读取权限及 SEG-Y 文件完整性。')
    except Exception as exc:result.update(error=str(exc),error_code='file',advice='请根据具体错误检查文件完整性、SEG-Y 格式及采样信息。')
    return result


def read_geometry(config):
    import segyio
    result = {'files': {}}
    geometries = {}
    for kind, filename in config['files'].items():
        try:
            path = Path(filename); before = path.stat()
            with segyio.open(str(path), 'r', ignore_geometry=True) as source:
                if source.tracecount < 1: raise ValueError('文件没有地震道')
                fields=config.get('input_headers',{}).get(kind,config['headers'])
                inline = np.asarray(source.attributes(fields['inline'])[:]).copy()
                crossline = np.asarray(source.attributes(fields['crossline'])[:]).copy()
                item = dict(inline=[int(inline.min()), int(inline.max())], crossline=[int(crossline.min()), int(crossline.max())], traces=source.tracecount)
            after = path.stat()
            if (before.st_size,before.st_mtime_ns) != (after.st_size,after.st_mtime_ns): raise ValueError('读取期间文件发生变化，请刷新范围')
            geometries[kind] = (inline,crossline); result['files'][kind] = item
        except Exception as exc: result['files'][kind] = {'error': str(exc)}
    if 'density' in geometries and 'impedance' in geometries:
        result['geometry_matches'] = all(np.array_equal(a,b) for a,b in zip(geometries['density'],geometries['impedance']))
    return result


def main():
    sys.stdout.reconfigure(encoding='utf-8',errors='replace')
    sys.stdin.reconfigure(encoding='utf-8')
    try:
        config = json.load(sys.stdin)
        result=preview_segy(config) if config.get('operation')=='preview' else read_geometry(config)
        print(json.dumps(result,ensure_ascii=False,allow_nan=False),flush=True)
        return 0
    except Exception as exc:
        print(json.dumps({'error':str(exc)},ensure_ascii=False),flush=True); return 1


if __name__ == '__main__': raise SystemExit(main())
