"""Large header fixtures test capacity without creating a 17 GB amplitude cube."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import segyio
from overpressure.segy_limits import MAX_TRACES,validate_trace_shape,duplicate_pair_count,SeismicCheckError
from overpressure.seismic_browser import SeismicDataset,MAX_MAP_POINTS
from overpressure.seismic_geometry import preview_segy
from overpressure.volume_reader import MAX_DISPLAY_CELLS


class HeaderFile:
    def __init__(self,n,ns=1644):
        self.tracecount=n;self.samples=np.arange(ns);self.ns=ns;self.closed=False;self.reads=[];self.header_reads=[]
        r=np.arange(n,dtype=np.int32)
        self.fields={189:r//2351+2871,193:r%2351+5951}
        self.fields[181]=self.fields[193]*25;self.fields[185]=self.fields[189]*25
        for field,value in ((71,1),(89,1),(109,1000),(115,ns),(117,2000)):
            self.fields[field]=np.broadcast_to(np.array(value,dtype=np.int32),(n,))
        self.bin={segyio.BinField.Interval:2000};self.trace=self
    def attributes(self,key):self.header_reads.append(key);return self.fields[key]
    def __getitem__(self,key):
        if not isinstance(key,tuple):raise AssertionError('Amplitude reads must be explicit trace slices')
        row,selection=key;sample=np.arange(self.ns)[selection];self.reads.append((row,np.size(sample)))
        return (np.asarray(sample,dtype=np.float32)*.01+row*.001).reshape(-1)
    def close(self):self.closed=True


class LargeSegyTests(unittest.TestCase):
    def test_limit_is_shared_and_distinguishes_sampling(self):
        self.assertEqual(MAX_TRACES,5_000_000);validate_trace_shape(5_000_000,1644)
        with self.assertRaises(SeismicCheckError) as caught:validate_trace_shape(5_000_001,1644)
        self.assertEqual(caught.exception.code,'capacity');self.assertIn('无需',caught.exception.advice)
        with self.assertRaises(SeismicCheckError) as caught:validate_trace_shape(1,1)
        self.assertEqual(caught.exception.code,'sampling')

    def test_compact_duplicates_preserve_signed_extremes_and_input_order(self):
        il=np.array([-2147483648,2147483647,-1,0,-1,1,1],np.int32)
        xl=np.array([2147483647,-2147483648,0,-1,0,2,3],np.int32);before=il.copy()
        self.assertEqual(duplicate_pair_count(il,xl),1);np.testing.assert_array_equal(il,before)
        rng=np.random.default_rng(42);il=rng.integers(-20,20,10000,dtype=np.int32);xl=rng.integers(-30,30,10000,dtype=np.int32)
        expected=len(il)-len(np.unique(np.column_stack((il,xl)),axis=0))
        self.assertEqual(duplicate_pair_count(il,xl),expected)

    def test_2635987_trace_preflight_reads_headers_once_and_section_is_bounded(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'large.sgy';path.touch();source=HeaderFile(2_635_987)
            config=dict(path=str(path),headers=dict(inline=189,crossline=193,x=181,y=185,coordinate_scalar=71,coordinate_units=89))
            with patch('segyio.open',return_value=source) as opened:
                result=preview_segy(config)
            self.assertTrue(result['passed'],result);opened.assert_called_once()
            self.assertEqual(result['traces'],2_635_987);self.assertEqual(result['map_points'],MAX_MAP_POINTS)
            self.assertEqual(result['duplicate_pairs'],0);self.assertEqual(source.reads,[]);self.assertTrue(source.closed)
            self.assertEqual(len(source.header_reads),len(set(source.header_reads)))
            source.closed=False
            with patch('segyio.open',return_value=source):ds=SeismicDataset(config)
            try:
                with patch.object(ds,'coordinates',wraps=ds.coordinates) as coordinates:
                    section,meta=ds.section('inline',position=2871)
                self.assertLessEqual(section.values.size,MAX_DISPLAY_CELLS)
                self.assertGreater(len(source.reads),0);self.assertLess(len(source.reads),2351)
                self.assertLessEqual(max(size for _,size in source.reads),1644)
                # Fixed sections build coordinates only for the chosen line.
                self.assertLessEqual(len(coordinates.call_args.args[1]),2351)
                ds.tree('xy');previous=ds._trees['xy'][0];ds.tree('xy')
                self.assertIs(ds._trees['xy'][0],previous)
            finally:ds.close()

    def test_capacity_failure_does_not_scan_headers_or_suggest_wrong_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'huge.sgy';path.touch()
            class OverLimit:
                tracecount=5_000_001;samples=np.arange(1644)
                def attributes(self,key):raise AssertionError('Over-limit headers must not be scanned')
                def close(self):pass
            with patch('segyio.open',return_value=OverLimit()):result=preview_segy(dict(path=str(path),headers={}))
            self.assertFalse(result['passed']);self.assertEqual(result['error_code'],'capacity')
            self.assertEqual(result['traces'],5_000_001);self.assertNotIn('请修改道头',result['advice'])

    def test_nearest_line_handles_full_signed_header_range(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'signed.sgy';path.touch();source=HeaderFile(4,3)
            source.fields[189]=np.array([-2147483648,2147483647,-2147483648,2147483647],np.int32)
            source.fields[193]=np.array([0,0,1,1],np.int32)
            with patch('segyio.open',return_value=source):ds=SeismicDataset(dict(path=str(path),headers=dict(inline=189,crossline=193)))
            try:
                _,meta=ds.section('inline',position=0)
                self.assertEqual(meta['position'],2147483647)
            finally:ds.close()
