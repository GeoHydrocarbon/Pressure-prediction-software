"""Real tiny SEG-Ys exercise reuse, invalidation and batch extraction."""
from copy import deepcopy
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import segyio

from overpressure.seismic_browser import SeismicDataset
from overpressure.well_seismic import ExtractionSession, extract, batch_extract, save_curves


class SeismicReuseTests(unittest.TestCase):
    def setUp(self):
        from tests.test_well_seismic import WellSeismicTests
        WellSeismicTests.setUp(self)
        self.config['geometry_cache_root']=str(self.folder/'geometry_cache')

    def test_import_geometry_is_memory_mapped_and_shared_without_header_rescan(self):
        ds=SeismicDataset(self.config);self.assertFalse(ds.geometry_cache_hit)
        expected=ds.inline.copy();ds.close()
        with patch.object(segyio.SegyFile,'attributes',side_effect=AssertionError('unexpected header scan')):
            ds=SeismicDataset(self.config)
            try:
                self.assertTrue(ds.geometry_cache_hit);self.assertIsInstance(ds.x,np.memmap)
                np.testing.assert_array_equal(ds.inline,expected)
                self.assertTrue(np.isfinite(ds.values(0,slice(None))).any())
            finally:ds.close()

    def test_changed_file_or_mapping_does_not_reuse_geometry(self):
        ds=SeismicDataset(self.config);ds.close()
        path=Path(self.config['path']);stat=path.stat();os.utime(path,ns=(stat.st_atime_ns,stat.st_mtime_ns+10000000))
        ds=SeismicDataset(self.config);self.assertFalse(ds.geometry_cache_hit);ds.close()
        cfg=deepcopy(self.config);cfg['headers']['x'],cfg['headers']['y']=cfg['headers']['y'],cfg['headers']['x']
        ds=SeismicDataset(cfg);self.assertFalse(ds.geometry_cache_hit);ds.close()

    def test_time_depth_change_reuses_raw_trace_and_spatial_tree(self):
        session=ExtractionSession();self.addCleanup(session.close)
        a=extract(self.request,session=session);ds=session.dataset;tree=ds.tree('xy')[0]
        self.config['time_depth_relations'][0]['config']['coefficients']=[100.,1000.]
        with patch.object(ds,'values',side_effect=AssertionError('raw trace should be cached')):
            b=extract(self.request,session=session)
        self.assertIs(ds,session.dataset);self.assertIs(tree,ds.tree('xy')[0])
        ca=next(c for c in a['curves'] if c['kind']=='seismic');cb=next(c for c in b['curves'] if c['kind']=='seismic')
        np.testing.assert_allclose(cb['values'],ca['values'])
        np.testing.assert_allclose(cb['depth'],np.asarray(ca['depth'])+100)

    def test_batch_opens_source_once_and_keeps_unbound_well_in_time_domain(self):
        request=dict(self.request,wells=['A','B'],batch_directory=str(self.folder/'batch'))
        with patch('overpressure.seismic_browser.SeismicDataset',wraps=SeismicDataset) as constructor:
            summary=batch_extract(request)
        self.assertEqual(constructor.call_count,1);self.assertEqual(summary['errors'],{})
        results={item['well']:item for item in [json.loads(Path(p).read_text(encoding='utf-8')) for p in summary['batch_files']]}
        refs,folder=save_curves(results['B'],self.folder/'well_B','井旁')
        self.assertEqual(refs[0]['axis_domain'],'time');self.assertIsNone(refs[0]['depth_min'])
        raw=pd.read_csv(refs[0]['raw_time_path']);self.assertEqual(len(raw),9);self.assertTrue(raw.value.notna().all())
        refs,_=save_curves(results['A'],self.folder/'well_A','井旁')
        self.assertEqual(refs[0]['axis_domain'],'depth')

    def test_persistent_worker_reuses_result_with_different_request_ids(self):
        one=dict(self.request,id='one',output_file=str(self.folder/'one.json'))
        two=dict(self.request,id='two',output_file=str(self.folder/'two.json'))
        run=subprocess.run([sys.executable,'-m','overpressure.well_seismic','--serve'],input=json.dumps(one)+'\n'+json.dumps(two)+'\n',encoding='utf-8',capture_output=True,timeout=30)
        self.assertEqual(run.returncode,0,run.stderr+run.stdout)
        events=[json.loads(line) for line in run.stdout.splitlines()]
        self.assertEqual([e['id'] for e in events if e['event']=='completed'],['one','two'])
        self.assertTrue(any('缓存' in e.get('message','') for e in events if e.get('id')=='two'))


class VolumeIndexReuseTests(unittest.TestCase):
    def test_reopen_skips_amplitude_hashes_but_force_and_changes_recheck(self):
        from tests.test_volume_pipeline import VolumePipelineTests
        from overpressure.volume_reader import prepare_index
        from overpressure.jobs import checked_sha256
        fixture=VolumePipelineTests();fixture.setUp();self.addCleanup(fixture.doCleanups)
        with redirect_stdout(io.StringIO()):
            out=fixture.predict();index=prepare_index(out)
            with patch('overpressure.volume_reader.checked_sha256',wraps=checked_sha256) as hashes:
                self.assertEqual(prepare_index(out),index)
                self.assertFalse(any(Path(c.args[0]).suffix=='.sgy' for c in hashes.call_args_list))
            with patch('overpressure.volume_reader.checked_sha256',wraps=checked_sha256) as hashes:
                prepare_index(out,force=True)
                self.assertEqual(sum(Path(c.args[0]).suffix=='.sgy' for c in hashes.call_args_list),2)
            stat=(out/'pressure.sgy').stat();os.utime(out/'pressure.sgy',ns=(stat.st_atime_ns,stat.st_mtime_ns+10000000))
            with patch('overpressure.volume_reader.checked_sha256',wraps=checked_sha256) as hashes:
                prepare_index(out)
                self.assertEqual(sum(Path(c.args[0]).suffix=='.sgy' for c in hashes.call_args_list),2)
