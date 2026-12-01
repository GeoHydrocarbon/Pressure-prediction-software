"""Shared SEG-Y capacity and compact, exact geometry validation."""
import numpy as np

MAX_TRACES = 5_000_000
HEADER_CHUNK = 262_144


class SeismicCheckError(ValueError):
    def __init__(self,message,code,advice,details=None):
        super().__init__(message);self.code=code;self.advice=advice;self.details=dict(details or {})


def validate_trace_shape(traces,samples):
    details=dict(traces=int(traces),samples=int(samples))
    if not 1 <= traces <= MAX_TRACES:
        raise SeismicCheckError(f'文件有 {traces:,} 道；当前支持 1～{MAX_TRACES:,} 道（500 万道）',
            'capacity','这是道数容量限制，请裁剪范围或分卷后导入；无需为此修改道头。',details)
    if samples < 2:
        raise SeismicCheckError(f'每道只有 {samples:,} 个采样点，至少需要 2 个',
            'sampling','请检查 SEG-Y 的采样点数及文件完整性。',details)


def duplicate_pair_count(inline,crossline):
    """One 8-byte key per trace; sort in place without an N×2 sort copy.

    SEG-Y line headers are signed 32-bit integers. Preserve their complete
    bit patterns, including negative and extreme line numbers.
    """
    inline,crossline=np.asarray(inline),np.asarray(crossline)
    if inline.ndim!=1 or inline.shape!=crossline.shape:raise ValueError('线号数组维度不一致')
    keys=np.empty(len(inline),dtype=np.uint64);words=keys.view(np.uint32).reshape(-1,2)
    for start in range(0,len(keys),HEADER_CHUNK):
        stop=min(start+HEADER_CHUNK,len(keys))
        for column,values in enumerate((inline,crossline)):
            part=values[start:stop]
            if not np.issubdtype(part.dtype,np.integer) or (part < -2147483648).any() or (part > 2147483647).any():
                raise ValueError('Inline/Crossline 必须为有符号 4 字节整数')
            words[start:stop,column]=part
    keys.sort(kind='quicksort')
    duplicates=0
    for start in range(1,len(keys),HEADER_CHUNK):
        stop=min(start+HEADER_CHUNK,len(keys))
        duplicates+=int(np.count_nonzero(keys[start:stop]==keys[start-1:stop-1]))
    return duplicates
