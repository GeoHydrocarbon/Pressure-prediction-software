from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from overpressure.config import Project
from overpressure.project_removal import plan_removal,removable
from overpressure.horizon_layers import add_layers


class ProjectRemovalTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        td=dict(method='polynomial',coefficients=[0.,2000.],time_unit='s',time_convention='twt',depth_unit='m')
        self.cfg=dict(data=dict(development_wells=['A','B'],validation_wells=['A'],blind_wells=[]),
            time_depth=td,seismic=dict(density_file='density.sgy',impedance_file='ip.sgy',time_depth_id='td'),
            project_data=dict(wells=[dict(name='A',curves=[dict(name='Depth'),dict(name='Pp')],time_depth_id='td'),dict(name='B',curves=[])],
                well_assets=[dict(kind='coordinates',path='heads.csv',wells=['A','B'],columns=dict(well='well'))],horizons=[dict(path='horizons.csv')],pressure_result='pressure'),
            workspace=dict(time_depth_relations=[dict(id='td',name='relation',config=td)],seismic_time_depth_id='td',
                results=[dict(artifact='final_model',path='model'),dict(artifact='seismic_volume',path='pressure')],
                seismic_volumes=[dict(path='density.sgy')],well_model='model',seismic_model='model',model_aliases={'model':'alias'}))
        self.project=Project(self.root/'project.yaml',self.cfg)
    def remove(self,record,layers=None):return plan_removal(self.project,record,layers or {})
    def test_relation_removes_links_and_active_draft_without_mutating_original(self):
        original=deepcopy(self.cfg);cfg,effects=self.remove(dict(relation_id='td'))
        self.assertEqual(self.cfg,original);self.assertEqual(cfg['workspace']['time_depth_relations'],[])
        self.assertEqual(cfg['workspace']['seismic_time_depth_id'],'');self.assertNotIn('time_depth_id',cfg['project_data']['wells'][0])
        self.assertEqual(cfg['time_depth']['method'],'unset');self.assertTrue(effects['clear_draft'])
    def test_well_relation_child_only_unlinks_well(self):
        cfg,_=self.remove(dict(well='A',well_time_depth=True))
        self.assertEqual(len(cfg['project_data']['wells']),2);self.assertNotIn('time_depth_id',cfg['project_data']['wells'][0])
        self.assertEqual(len(cfg['workspace']['time_depth_relations']),1)
    def test_model_clears_all_selectors_but_keeps_historical_result(self):
        cfg,_=self.remove(dict(model=True,path='model'))
        self.assertEqual(cfg['workspace']['well_model'],'');self.assertEqual(cfg['workspace']['seismic_model'],'')
        self.assertEqual(cfg['workspace']['model_aliases'],{});self.assertEqual(len(cfg['workspace']['results']),1)
    def test_result_and_seismic_file_remove_duplicate_references(self):
        cfg,_=self.remove(dict(result='seismic_volume',path='pressure'))
        self.assertEqual(cfg['project_data']['pressure_result'],'');self.assertEqual(len(cfg['workspace']['results']),1)
        cfg,_=self.remove(dict(seismic_source=True,path='density.sgy'))
        self.assertEqual(cfg['workspace']['seismic_volumes'],[]);self.assertEqual(cfg['seismic']['density_file'],'')
        self.assertEqual(cfg['seismic']['impedance_file'],'ip.sgy')
    def test_well_removal_cleans_roles_and_shared_spatial_file(self):
        cfg,_=self.remove(dict(well='A'))
        self.assertEqual([w['name'] for w in cfg['project_data']['wells']],['B'])
        self.assertEqual(cfg['data']['development_wells'],['B']);self.assertEqual(cfg['data']['validation_wells'],[])
        asset=cfg['project_data']['well_assets'][0];self.assertEqual(asset['wells'],['B']);self.assertEqual(asset['excluded_wells'],['A'])
    def test_one_asset_and_one_curve_do_not_remove_well(self):
        cfg,_=self.remove(dict(well='A',asset=0,path='heads.csv'))
        self.assertEqual(len(cfg['project_data']['wells']),2);self.assertEqual(cfg['project_data']['well_assets'][0]['wells'],['B'])
        cfg,_=self.remove(dict(well='A',curve='Pp'));self.assertEqual([c['name'] for c in cfg['project_data']['wells'][0]['curves']],['Depth'])
    def test_layer_deletion_survives_reload_and_last_layer_removes_source(self):
        summary=dict(source=str(self.root/'horizons.csv'),path='cache.npz',names=['H1','H2'],settings={})
        layers=add_layers({},summary);ident=next(k for k,v in layers.items() if v['name']=='H1')
        cfg,effects=self.remove(dict(layer=ident),layers)
        self.assertEqual(cfg['project_data']['horizons'][0]['excluded_layers'],['H1'])
        summary['settings']=cfg['project_data']['horizons'][0]
        self.assertEqual([v['name'] for v in add_layers({},summary).values()],['H2'])
        project=Project(self.project.path,cfg);remaining=next(iter(effects['layers']))
        cfg,_=plan_removal(project,dict(layer=remaining),effects['layers']);self.assertEqual(cfg['project_data']['horizons'],[])
    def test_groups_are_not_objects_and_stale_asset_index_is_rejected(self):
        self.assertFalse(removable(dict(group='井')));self.assertTrue(removable(dict(time_depth=True)))
        with self.assertRaisesRegex(ValueError,'改变'):self.remove(dict(asset=0,path='different.csv'))

    def test_removed_objects_cannot_be_restored_by_comparison_preferences(self):
        self.cfg['workspace']['well_seismic']=dict(common=dict(relation='td',sources={'density.sgy':{'checked':True}}),wells={'A':dict(relation='td',curves=['Pp'],sources={'density.sgy':{'pair':'Pp'}})})
        cfg,_=self.remove(dict(relation_id='td'))
        self.assertIsNone(cfg['workspace']['well_seismic']['wells']['A']['relation'])
        cfg,_=self.remove(dict(well='A',curve='Pp'))
        pref=cfg['workspace']['well_seismic']['wells']['A'];self.assertEqual(pref['curves'],[]);self.assertEqual(pref['sources']['density.sgy']['pair'],'')
        cfg,_=self.remove(dict(seismic_source=True,path='density.sgy'))
        self.assertEqual(cfg['workspace']['well_seismic']['common']['sources'],{})

    def test_plane_data_and_view_removals_keep_other_objects(self):
        ws=self.cfg['workspace'];ws['plane_attributes']=[dict(id='p',path='planes/p')]
        ws['map']=dict(source='density.sgy',plane_layers=[dict(path='planes/p')],sections=[dict(view_id='s')])
        ws['section_views']=[dict(id='s',source='density.sgy')]
        ws['plane_map_views']=[dict(id='m',layers=[dict(path='planes/p')])]
        cfg,_=self.remove(dict(plane_attribute='p',path='planes/p'))
        self.assertEqual(cfg['workspace']['plane_attributes'],[]);self.assertEqual(cfg['workspace']['map']['plane_layers'],[])
        self.assertEqual(cfg['workspace']['plane_map_views'][0]['layers'],[]);self.assertEqual(cfg['workspace']['section_views'],ws['section_views'])
        cfg,_=self.remove(dict(section_view='s',path='density.sgy'))
        self.assertEqual(cfg['workspace']['section_views'],[]);self.assertEqual(cfg['seismic']['density_file'],'density.sgy')
        cfg,_=self.remove(dict(plane_map_view='m'));self.assertEqual(cfg['workspace']['plane_attributes'],ws['plane_attributes'])

    def test_removing_prediction_result_cleans_linked_well_prediction_curves(self):
        self.cfg['workspace']['results'].append(dict(artifact='predict-wells',path='pred_run_1'))
        self.cfg['project_data']['wells'][0]['curves'].append(
            dict(name='预测压力·XGBoost',column='Pp_pred',unit='MPa',role='prediction',method='ml:xgboost',result='pred_run_1',path='pred_run_1/per_well/001_A_predictions.csv')
        )
        cfg,effects=self.remove(dict(result='predict-wells',path='pred_run_1'))
        self.assertTrue(effects['spatial'])
        self.assertEqual([c['name'] for c in cfg['project_data']['wells'][0]['curves']],['Depth','Pp'])
