"""Analytic SEG-Y fixtures verify geometry, alignment and persisted curves."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import unittest
import numpy as np
import pandas as pd
from overpressure.well_seismic import extract,interpolate_valid,save_curves,export_frame


class WellSeismicTests(unittest.TestCase):
    def setUp(self):
        from tests.test_well_overlays import WellOverlayTests
        fixture=WellOverlayTests();fixture.setUp();self.addCleanup(fixture.doCleanups)
        self.config=deepcopy(fixture.config);self.folder=fixture.folder;self.refs=fixture.refs
        self.config['unit']='kPa';self.config['label']='Pressure'
        self.request=dict(well='A',sources=[dict(config=self.config,unit='kPa',pair='Pp')],curves=self.refs,
            max_distance=25,mode='nearest',output_file=str(self.folder/'preview.json'))

    def test_nearest_full_trace_and_normalized_pressure_difference(self):
        result=extract(self.request)
        seismic=next(c for c in result['curves'] if c['kind']=='seismic')
        np.testing.assert_allclose(seismic['values'],(np.arange(9)+1021)/1000)
        np.testing.assert_allclose(seismic['depth'],np.arange(1000,1018,2))
        self.assertEqual(seismic['unit'],'MPa');self.assertEqual(set(seismic['crossline']),{21})
        stat=result['statistics'][0];self.assertEqual(stat['count'],9)
        expected=(np.arange(9)+1021)/1000-(np.arange(9)+20)
        self.assertAlmostEqual(stat['rmse'],np.sqrt(np.mean(expected**2)))
        delta=result['curves'][-1]['values'];self.assertIsNone(delta[-1])
        json.dumps(result,allow_nan=False)

    def test_trajectory_follows_different_traces_and_keeps_uncovered_tail_empty(self):
        self.request['mode']='trajectory';self.request['max_distance']=12.5
        result=extract(self.request);c=next(c for c in result['curves'] if c['kind']=='seismic')
        self.assertEqual(c['crossline'][0],21);self.assertEqual(c['crossline'][8],22)
        self.assertIsNone(c['values'][-1]);self.assertEqual(c['crossline'][-1],22)
        self.assertAlmostEqual(c['values'][0],1.021);self.assertAlmostEqual(c['values'][8],1.030)

    def test_equal_nearest_and_far_well_are_rejected(self):
        heads=Path(self.config['well_assets'][0]['path']);frame=pd.read_csv(heads);frame['X']=frame.X.astype(float)
        frame.loc[frame.well=='A','X']=300537.5;frame.to_csv(heads,index=False)
        with self.assertRaisesRegex(ValueError,'唯一最近道'):extract(self.request)
        frame.loc[frame.well=='A','X']=399999;frame.to_csv(heads,index=False)
        with self.assertRaisesRegex(ValueError,'唯一最近道'):extract(self.request)

    def test_nearest_preserves_selected_trace_delay(self):
        heads=Path(self.config['well_assets'][0]['path']);frame=pd.read_csv(heads)
        frame.loc[frame.well=='A','X']=300500;frame.to_csv(heads,index=False)
        result=extract(self.request);c=next(c for c in result['curves'] if c['kind']=='seismic')
        self.assertEqual(c['time'][0],1002);self.assertEqual(c['time'][-1],1018)
        self.assertEqual(c['depth'][0],1002);self.assertAlmostEqual(c['values'][0],1.020)

    def test_owt_and_table_range_no_extrapolation(self):
        table=self.folder/'td.csv';pd.DataFrame(dict(time=[.501,.507],depth=[1002,1014])).to_csv(table,index=False)
        self.config['time_depth_relations'][0]['config']=dict(method='table',table_file=str(table),time_unit='s',time_convention='owt',depth_unit='m')
        result=extract(self.request);c=next(c for c in result['curves'] if c['kind']=='seismic')
        self.assertIsNone(c['depth'][0]);self.assertIsNone(c['depth'][-1]);self.assertEqual(c['depth'][1],1002)
        self.assertEqual(c['time'][0],1000);self.assertTrue(result['warnings'])
        self.config['time_convention']='owt'
        self.config['time_depth_relations'][0]['config']=dict(method='polynomial',coefficients=[0,1000],time_unit='s',time_convention='twt',depth_unit='m')
        result=extract(self.request);c=next(c for c in result['curves'] if c['kind']=='seismic')
        self.assertEqual(c['time'][0],2000);self.assertEqual(c['depth'][0],2000)

    def test_multiple_attributes_keep_distinct_sampling_and_units(self):
        second=deepcopy(self.request['sources'][0]);second.update(unit='g/cc*m/s',pair='');second['config']['label']='Impedance'
        self.request['sources'].append(second);result=extract(self.request)
        curves=[c for c in result['curves'] if c['kind']=='seismic'];self.assertEqual(len(curves),2)
        self.assertEqual([c['unit'] for c in curves],['MPa','g/cc*m/s']);self.assertNotEqual(curves[0]['name'],curves[1]['name'])
        self.assertEqual(len(result['statistics']),1)

    def test_missing_relation_trajectory_and_incompatible_pair_fail(self):
        self.config['well_library'][0].pop('time_depth_id')
        with self.assertRaisesRegex(ValueError,'时深关系'):extract(self.request)
        self.config['well_library'][0]['time_depth_id']=self.config['time_depth_relations'][0]['id']
        self.request['sources'][0]['pair']='AC'
        with self.assertRaisesRegex(ValueError,'单位不一致'):extract(self.request)
        self.request['sources'][0]['pair']='';self.request['mode']='trajectory'
        self.config['well_assets']=self.config['well_assets'][:1]
        with self.assertRaisesRegex(ValueError,'井轨迹'):extract(self.request)

    def test_interpolation_keeps_missing_gaps_and_duplicate_depths_empty(self):
        z=[0,1,2,3,4,20,21];x=[0,1,np.nan,3,4,20,21]
        y=interpolate_valid(z,x,[-1,.5,1.5,2,3.5,10,20.5,22])
        np.testing.assert_allclose(y,[np.nan,.5,np.nan,np.nan,3.5,np.nan,20.5,np.nan],equal_nan=True)
        y=interpolate_valid([0,1,1,2],[0,1,1,2],[.5,1,1.5]);self.assertTrue(np.isnan(y).all())

    def test_save_roundtrip_and_export_preserve_provenance_and_no_overwrite(self):
        from overpressure.well_library import inspect_curve_file
        result=extract(self.request);refs,folder=save_curves(result,self.folder/'saved','Extract')
        self.assertEqual(len(refs),1);ref=refs[0];self.assertEqual(ref['role'],'derived')
        raw=pd.read_csv(ref['path']);self.assertIn('trace_index',raw);self.assertEqual(len(raw),9)
        parsed=inspect_curve_file(ref['path'],forced_well='A',definitions=[dict(column='value',name=ref['name'],unit='MPa')])
        self.assertEqual(parsed[0]['name'],'A');meta=json.loads((folder/'extraction.json').read_text(encoding='utf-8'))
        self.assertIn('source_stamp',meta['curves'][2]['provenance']);self.assertIn('sha256',meta['curves'][0]['provenance'])
        self.assertEqual(set(export_frame(result).kind),{'well','seismic','difference'})
        with self.assertRaisesRegex(ValueError,'已存在'):save_curves(result,self.folder/'saved','Extract',[ref['name']])

    def test_worker_protocol_returns_readable_result(self):
        run=subprocess.run([sys.executable,'-m','overpressure.well_seismic'],input=json.dumps(self.request),encoding='utf-8',capture_output=True,timeout=30)
        self.assertEqual(run.returncode,0,run.stderr+run.stdout)
        self.assertEqual(json.loads(run.stdout.splitlines()[-1])['event'],'completed')
        self.assertEqual(json.loads(Path(self.request['output_file']).read_text(encoding='utf-8'))['well'],'A')
