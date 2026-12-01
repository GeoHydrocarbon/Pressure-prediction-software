import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
import numpy as np
import segyio
from overpressure.predict_volume import predict
from overpressure.volume_reader import prepare_index,VolumeReader


class ProjectSeismicBackendTests(unittest.TestCase):
    def test_different_header_layouts_predict_and_index_using_density_mapping(self):
        from test_volume_pipeline import VolumePipelineTests
        f=VolumePipelineTests();f.setUp();self.addCleanup(f.doCleanups)
        legacy=dict(inline=21,crossline=1,x=73,y=77,coordinate_scalar=71,coordinate_units=89)
        standard=dict(inline=189,crossline=193,x=181,y=185,coordinate_scalar=71,coordinate_units=89)
        with segyio.open(str(f.folder/'ip.sgy'),'r+',ignore_geometry=True) as source:
            for i in range(f.n):
                h=source.header[i];source.header[i]={189:int(h[21]),193:int(h[1]),181:int(h[73]),185:int(h[77]),21:0,1:0}
        f.project.settings['seismic'].update(header_fields=standard,input_headers=dict(density=legacy,impedance=standard))
        with redirect_stdout(StringIO()):
            out=predict(f.project,f.bundle,line_range=(1,1,100,101));index=prepare_index(out)
        result=json.loads((out/'result.json').read_text(encoding='utf-8'))
        self.assertTrue(result['round_trip_verified']);self.assertEqual(result['shape'],[2,7])
        self.assertTrue(all(v==0 for v in result['input_inspection']['header_mismatches'].values()))
        reader=VolumeReader(index)
        try:
            self.assertEqual(list(reader.index.crossline),[100,101]);values=reader.values(0,slice(None))
            self.assertTrue(np.all(values[np.isfinite(values)]==7))
        finally:reader.close()
