import json
import unittest
from contextlib import redirect_stdout
from io import StringIO


class PredictionRelationTests(unittest.TestCase):
    def test_result_records_explicit_relation_and_configuration_snapshot(self):
        from test_volume_pipeline import VolumePipelineTests
        from overpressure.predict_volume import predict
        fixture=VolumePipelineTests();fixture.setUp();self.addCleanup(fixture.doCleanups)
        fixture.project.settings['seismic'].update(time_depth_id='selected-relation',time_depth_name='Calibrated relation')
        with redirect_stdout(StringIO()):out=predict(fixture.project,fixture.bundle,trace_count=2)
        result=json.loads((out/'result.json').read_text(encoding='utf-8'))
        self.assertEqual(result['time_depth_relation'],dict(id='selected-relation',name='Calibrated relation',source='explicit_selection'))
        self.assertEqual(result['time_depth'],fixture.project.settings['time_depth']);self.assertTrue(result['round_trip_verified'])
