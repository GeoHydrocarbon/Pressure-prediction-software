"""Analytic SEG-Y samples distinguish full saved data from map previews."""
from copy import deepcopy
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

from overpressure.plane_attribute import extract_planes,load_preview,horizon_names


class PlaneAttributeTests(unittest.TestCase):
    def setUp(self):
        from tests.test_seismic_browser import SeismicBrowserTests
        fixture=SeismicBrowserTests();fixture.setUp();self.addCleanup(fixture.doCleanups)
        self.folder=fixture.path.parent;self.config=fixture.config;self.pairs=fixture.pairs
        self.request=dict(source=self.config,name='Plane',mode='time',time_ms=1004,unit='kPa',output_dir=str(self.folder/'planes'),window_ms=0,count=1)

    def read(self,record):
        folder=Path(record['path']);return json.loads((folder/'plane.json').read_text(encoding='utf-8')),np.load(folder/'values.npy')

    def test_exact_time_and_batch_offsets_preserve_geometry_and_units(self):
        self.request.update(count=2,increment_ms=2,line_range=[10,11,20,22])
        records=extract_planes(self.request);self.assertEqual(len(records),2)
        a,x=self.read(records[0]);b,y=self.read(records[1]);self.assertEqual(a['points'],5)
        self.assertEqual(a['unit'],'MPa');self.assertEqual(a['valid_points'],5)
        self.assertEqual(a['source_unit'],'kPa');self.assertEqual(a['unit_conversion_factor'],.001)
        np.testing.assert_allclose(y-x,.001,rtol=1e-4)
        self.assertEqual(Path(records[0]['path']).parent,Path(records[1]['path']).parent)
    def test_source_can_be_unavailable_after_extraction_and_display_never_opens_segy(self):
        record=extract_planes(self.request)[0];Path(self.config['path']).unlink()
        with patch('segyio.open',side_effect=AssertionError('display must not read SEG-Y')):
            meta,preview=load_preview(record['path'],limit=3)
        self.assertEqual(meta['points'],len(self.pairs));self.assertEqual(len(preview['values']),3)

    def test_window_statistics_and_edge_coverage(self):
        self.request.update(unit='Amplitude',window_ms=4)
        record=extract_planes(self.request)[0];_,values=self.read(record)
        self.assertEqual(values[0],1021);self.assertEqual(values[1],1023)
        self.assertTrue((np.load(Path(record['path'])/'sample_count.npy')==3).all())
        self.request['time_ms']=1000;record=extract_planes(self.request)[0];_,values=self.read(record);self.assertTrue(np.isnan(values).all())
        self.request['min_valid_fraction']=2/3;record=extract_planes(self.request)[0];_,values=self.read(record)
        self.assertTrue(np.isnan(values[0]));self.assertEqual(values[1],1021.5)

    def test_null_samples_are_not_bridged_or_filled(self):
        with segyio.open(self.config['path'],'r+',ignore_geometry=True) as source:
            trace=source.trace[1].copy();trace[2]=np.nan;source.trace[1]=trace
        self.request.update(unit='Amplitude',time_ms=1003)
        _,values=self.read(extract_planes(self.request)[0]);self.assertTrue(np.isnan(values[1]))
        self.request.update(time_ms=1004,window_ms=4)
        _,values=self.read(extract_planes(self.request)[0]);self.assertTrue(np.isnan(values[1]))
        self.request['min_valid_fraction']=2/3
        _,values=self.read(extract_planes(self.request)[0]);self.assertEqual(values[1],1023)

    def test_horizon_name_selection_holes_and_provenance(self):
        path=self.folder/'horizons.csv'
        pairs=self.pairs[:5]
        pd.DataFrame(dict(IL=[p[0] for p in pairs]*2,XL=[p[1] for p in pairs]*2,T=[1004]*5+[1008]*5,H=['H1']*5+['H2']*5)).to_csv(path,index=False)
        config=dict(path=str(path),coordinates='lines',columns=dict(inline='IL',crossline='XL',time='T',name='H'),time_unit='ms',time_convention='twt')
        self.assertEqual(horizon_names(config),['H1','H2'])
        self.request.update(mode='horizon',horizon=config,horizon_name='H1')
        record=extract_planes(self.request)[0];meta,values=self.read(record)
        self.assertEqual(np.isfinite(values).sum(),5);self.assertTrue(np.isnan(values[5:]).all())
        self.assertEqual(meta['parameters']['horizon_name'],'H1');self.assertIn('horizon_stamp',meta['parameters'])

    def test_saved_file_change_and_input_change_are_detected(self):
        record=extract_planes(self.request)[0];path=Path(record['path'])/'values.npy';data=np.load(path);data[0]+=1;np.save(path,data)
        with self.assertRaisesRegex(ValueError,'发生变化'):load_preview(record['path'])
        from overpressure.seismic_browser import SeismicDataset
        original=SeismicDataset.values
        def mutate(ds,*args):
            value=original(ds,*args);path=Path(self.config['path']);stat=path.stat();os.utime(path,ns=(stat.st_atime_ns,stat.st_mtime_ns+10000000));return value
        with patch.object(SeismicDataset,'values',mutate):
            with self.assertRaisesRegex(ValueError,'发生变化'):extract_planes(self.request)

    def test_cancel_does_not_publish_completed_plane(self):
        from overpressure.jobs import Cancelled
        cancel=self.folder/'cancel';self.request['cancel_file']=str(cancel)
        def progress(message):
            if '/11' in message:cancel.write_text('cancel')
        with self.assertRaises(Cancelled):extract_planes(self.request,progress)
        self.assertEqual(list((self.folder/'planes').glob('*/plane_*/plane.json')),[])

    def test_worker_protocol(self):
        request=dict(self.request,output_file=str(self.folder/'result.json'))
        run=subprocess.run([sys.executable,'-m','overpressure.plane_attribute'],input=json.dumps(request),encoding='utf-8',capture_output=True,timeout=30)
        self.assertEqual(run.returncode,0,run.stderr+run.stdout)
        result=json.loads(Path(request['output_file']).read_text(encoding='utf-8'));self.assertEqual(len(result['planes']),1)

    def test_csv_export_uses_all_saved_points_and_shared_times(self):
        from overpressure.plane_attribute import export_csv
        record=extract_planes(dict(self.request,start_shift_ms=2))[0];target=self.folder/'export.csv'
        export_csv(record['path'],target);frame=pd.read_csv(target)
        self.assertEqual(len(frame),len(self.pairs));self.assertTrue((frame.time_ms==1006).all());self.assertEqual(set(frame.unit),{'MPa'})
        np.testing.assert_allclose(frame['values'],np.load(Path(record['path'])/'values.npy'))

    def test_cancelled_csv_export_does_not_replace_existing_file(self):
        from overpressure.plane_attribute import export_csv
        from overpressure.jobs import Cancelled
        record=extract_planes(self.request)[0];target=self.folder/'export.csv';target.write_text('existing')
        cancel=self.folder/'cancel';cancel.write_text('cancel')
        with self.assertRaises(Cancelled):export_csv(record['path'],target,cancel)
        self.assertEqual(target.read_text(),'existing');self.assertEqual(list(self.folder.glob('*.partial')),[])

    def test_map_preview_samples_both_line_directions_without_interpolation(self):
        from overpressure.plane_attribute import preview_indices
        il=np.repeat(np.arange(500),500);xl=np.tile(np.arange(500),500);rows=preview_indices(il,xl)
        self.assertLessEqual(len(rows),50000)
        self.assertEqual(len(np.unique(il[rows]))*len(np.unique(xl[rows])),len(rows))

    def test_copied_plane_accepts_timestamp_changes_after_content_verification(self):
        record=extract_planes(self.request)[0];path=Path(record['path'])/'values.npy';stat=path.stat();os.utime(path,ns=(stat.st_atime_ns,stat.st_mtime_ns+10000000))
        meta,data=load_preview(record['path']);self.assertEqual(len(data['values']),len(self.pairs))

    def test_batch_numeric_path_matches_single_plane_for_nulls_edges_and_all_statistics(self):
        from overpressure.plane_attribute import trace_planes,sampled_value,window_value
        data=np.array([-2.,0,5,np.nan,9,-10,12,11,8]);positions=np.array([-2.,-.5,-1e-8,0,.5,2.,3.2,7.5,8.,8+1e-8,9.])
        for width,half in ((0,0),(4,1),(50,12.5)):
            for statistic in ('mean','rms','min','max','absmax'):
                for fraction in (1.,2/3,.25):
                    values,counts=trace_planes(data,0,positions,9,width,half,statistic,fraction)
                    expected=[sampled_value(data,0,p,9) if width==0 else window_value(data,0,p,9,half,statistic,fraction) for p in positions]
                    np.testing.assert_allclose(values,[item[0] for item in expected],rtol=1e-12,atol=1e-12,equal_nan=True)
                    np.testing.assert_array_equal(counts,[item[1] for item in expected])

    def test_large_sample_does_not_contaminate_other_batch_windows(self):
        from overpressure.plane_attribute import trace_planes
        values,counts=trace_planes(np.array([1e30,1.,2.,3.,4.]),0,np.array([0.,3.]),5,2,1,'mean',1)
        self.assertTrue(np.isnan(values[0]));self.assertEqual(values[1],3);self.assertEqual(counts[1],3)
