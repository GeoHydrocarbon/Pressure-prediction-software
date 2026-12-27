"""Plan reference-only removals on a copy, then persist before updating widgets."""
from copy import deepcopy
from pathlib import Path
from .config import Project


def unset_time_depth():
    return dict(method='unset',coefficients=[],table_file='',time_unit='s',time_convention='twt',depth_unit='m')


def same_relation(a,b,resolve):
    if a.get('method')!=b.get('method'):return False
    keys=('time_unit','time_convention','depth_unit')
    if any(a.get(k)!=b.get(k) for k in keys):return False
    if a.get('method')=='table':return resolve(a.get('table_file',''))==resolve(b.get('table_file',''))
    return a.get('coefficients')==b.get('coefficients')


def removable(record):
    if record.get('group'):return False
    return any(key in record for key in ('relation_id','time_depth','well_time_depth','well_formations','basin_root','well','curve','asset','horizon','layer','model','result','seismic_source','extra_volume','batch','plane_attribute','section_view','plane_map_view'))


def plan_removal(project,record,layers):
    cfg=deepcopy(project.settings);ws=cfg.setdefault('workspace',{});pd=cfg.setdefault('project_data',{})
    pd.setdefault('wells',[]);pd.setdefault('well_assets',[]);pd.setdefault('horizons',[])
    effects=dict(clear_draft=False,path='',spatial=False,well='',batch=record.get('batch'),layers=deepcopy(layers),messages=[])
    def key(path):return str(project.resolve(path)).casefold() if path else ''
    target=key(record.get('path',''));effects['path']=target
    effects['plane_attribute']=record.get('plane_attribute');effects['section_view']=record.get('section_view')
    effects['plane_map_view']=record.get('plane_map_view')
    def clear_model_selectors():
        for field in ('well_model','seismic_model','refit_cv'):
            if target and key(ws.get(field,''))==target:ws[field]='';effects['messages'].append('清空'+{'well_model':'井预测模型','seismic_model':'地震预测模型','refit_cv':'交叉验证记录'}[field]+'选择')
    if record.get('plane_map_view'):
        if not any(r['id']==record['plane_map_view'] for r in ws.get('plane_map_views',[])):raise ValueError('图窗对象已改变，请重新选择')
        ws['plane_map_views']=[r for r in ws.get('plane_map_views',[]) if r['id']!=record['plane_map_view']]
        effects['messages'].append('移除平面图窗；所有平面数据对象保留')
    elif record.get('plane_attribute'):
        if not any(r['id']==record['plane_attribute'] and key(r['path'])==target for r in ws.get('plane_attributes',[])):raise ValueError('平面对象已改变，请重新选择')
        ws['plane_attributes']=[r for r in ws.get('plane_attributes',[]) if r['id']!=record['plane_attribute']]
        ws.setdefault('map',{})['plane_layers']=[r for r in ws.get('map',{}).get('plane_layers',[]) if key(r['path'])!=target]
        for view in ws.get('plane_map_views',[]):view['layers']=[r for r in view.get('layers',[]) if key(r['path'])!=target]
        effects['messages'].append('移除该平面在底图中的显示；原始地震与已保存的平面文件保留')
    elif record.get('section_view'):
        if not any(r['id']==record['section_view'] for r in ws.get('section_views',[])):raise ValueError('剖面视图已改变，请重新选择')
        ws['section_views']=[r for r in ws.get('section_views',[]) if r['id']!=record['section_view']]
        ws.setdefault('map',{})['sections']=[r for r in ws.get('map',{}).get('sections',[]) if r.get('view_id')!=record['section_view']]
        effects['messages'].append('关闭对应剖面视图；源地震数据保留')
    elif record.get('relation_id'):
        ident=record['relation_id'];entries=ws.get('time_depth_relations',[])
        entry=next((e for e in entries if e['id']==ident),None)
        if entry is None:raise ValueError('时深关系已改变，请重新选择对象')
        ws['time_depth_relations']=[e for e in entries if e['id']!=ident]
        for well in pd['wells']:
            if well.get('time_depth_id')==ident:well.pop('time_depth_id');effects['messages'].append('解除井 '+well['name']+' 的时深关联')
        if ws.get('seismic_time_depth_id')==ident:
            ws['seismic_time_depth_id']='';effects['messages'].append('清空地震预测时深关系选择，预测前必须重新选择')
        if cfg.get('seismic',{}).get('time_depth_id')==ident:
            cfg['seismic'].pop('time_depth_id',None);cfg['seismic'].pop('time_depth_name',None)
        if same_relation(cfg.get('time_depth',{}),entry['config'],key):
            cfg['time_depth']=unset_time_depth();effects['clear_draft']=True;effects['messages'].append('清除相同的当前编辑设置')
        effects['spatial']=True
    elif record.get('time_depth'):
        cfg['time_depth']=unset_time_depth();effects['clear_draft']=True;effects['messages'].append('清除当前编辑设置；已加载的其他关系保留')
    elif record.get('well_time_depth'):
        for well in pd['wells']:
            if well['name']==record['well']:well.pop('time_depth_id',None)
        effects['spatial']=True
    elif record.get('well_formations'):
        for well in pd['wells']:
            if well['name']==record['well']:well.pop('formations',None)
        effects['messages'].append('清除井 '+record['well']+' 的地层分层记录；不影响 1D 盆地模拟已保存配置')
    elif record.get('basin_root'):
        bname=record.get('basin_well','')
        bm=cfg.setdefault('basin_modeling',{})
        wells_map=bm.get('wells',{}) if isinstance(bm,dict) else {}
        if not isinstance(wells_map,dict) or bname not in wells_map:
            raise ValueError('该井的 1D 盆地模拟配置已移除，请刷新后重试')
        wells_map.pop(bname,None)
        if bm.get('active_well')==bname:
            bm['active_well']=next(iter(wells_map),'')
        effects['basin_well']=bname
        effects['messages'].append('移除该井的 1D 盆地模拟配置；磁盘上的已有模拟成果与测井曲线保留')
    elif record.get('model'):
        ws['results']=[r for r in ws.get('results',[]) if not (r.get('artifact')=='final_model' and key(r['path'])==target)]
        ws['model_aliases']={p:name for p,name in ws.get('model_aliases',{}).items() if key(p)!=target}
        clear_model_selectors()
    elif record.get('result'):
        ws['results']=[r for r in ws.get('results',[]) if key(r['path'])!=target]
        if key(pd.get('pressure_result',''))==target:pd['pressure_result']=''
        removed_curves=0
        for well in pd['wells']:
            before=len(well.get('curves',[]))
            well['curves']=[c for c in well.get('curves',[]) if not (c.get('role')=='prediction' and key(c.get('result',''))==target)]
            removed_curves+=before-len(well['curves'])
        if removed_curves:
            effects['spatial']=True
            effects['messages'].append(f'同步清理对应井下的 {removed_curves} 条预测压力曲线引用')
        clear_model_selectors()
    elif record.get('seismic_source') or record.get('extra_volume'):
        ws['section_views']=[r for r in ws.get('section_views',[]) if key(r['source'])!=target]
        ws['seismic_volumes']=[r for r in ws.get('seismic_volumes',[]) if key(r['path'])!=target]
        for field in ('density_file','impedance_file'):
            if key(cfg['seismic'].get(field,''))==target:cfg['seismic'][field]='';effects['messages'].append('清空'+{'density_file':'地震密度输入','impedance_file':'地震波阻抗输入'}[field])
        for kind,binding in list(cfg['seismic'].get('source_bindings',{}).items()):
            if key(binding.get('path',''))==target:
                cfg['seismic']['source_bindings'].pop(kind,None);cfg['seismic'].get('input_headers',{}).pop(kind,None)
    elif 'asset' in record:
        index=record['asset'];assets=pd['well_assets']
        if not 0<=index<len(assets) or key(assets[index]['path'])!=target:raise ValueError('空间数据引用已改变，请重新选择对象')
        asset=assets[index];well=record.get('well')
        if well and len(asset.get('wells',[]))>1:
            asset['wells']=[name for name in asset['wells'] if name!=well]
            asset['excluded_wells']=list(dict.fromkeys([*asset.get('excluded_wells',[]),well]))
        else:assets.pop(index)
        effects['spatial']=True
    elif 'horizon' in record or 'layer' in record:
        layer=layers.get(record.get('layer')) if 'layer' in record else None
        if 'layer' in record and layer is None:raise ValueError('层位已改变，请重新选择')
        source=key(layer['source']) if layer else target
        if layer:
            effects['layers'].pop(record['layer'])
            remaining=any(key(e['source'])==source for e in effects['layers'].values())
            if remaining:
                for entry in pd['horizons']:
                    if key(entry['path'])==source:entry['excluded_layers']=list(dict.fromkeys([*entry.get('excluded_layers',[]),layer['name']]))
            else:pd['horizons']=[e for e in pd['horizons'] if key(e['path'])!=source]
        else:
            pd['horizons']=[e for e in pd['horizons'] if key(e['path'])!=source]
            effects['layers']={k:e for k,e in effects['layers'].items() if key(e['source'])!=source}
    elif record.get('well'):
        name=record['well'];effects['well']=name;effects['spatial']=True
        well=next((w for w in pd['wells'] if w['name']==name),None)
        if well is None:raise ValueError('井已改变，请重新选择')
        if 'curve' in record:
            if not any(c['name']==record['curve'] for c in well['curves']):raise ValueError('曲线已改变，请重新选择')
            well['curves']=[c for c in well['curves'] if c['name']!=record['curve']]
            effects['messages'].append('关闭当前井曲线预览；后续绘图需重新选择曲线')
        else:
            pd['wells']=[w for w in pd['wells'] if w['name']!=name]
            for field in ('development_wells','validation_wells','blind_wells'):
                cfg['data'][field]=[w for w in cfg['data'].get(field,[]) if w!=name]
            cfg.setdefault('well_prediction',{})['library_wells']=[w for w in cfg.get('well_prediction',{}).get('library_wells',[]) if w!=name]
            assets=[]
            for asset in pd['well_assets']:
                if asset.get('well_name')==name:continue
                if name in asset.get('wells',[]):
                    asset['wells']=[w for w in asset['wells'] if w!=name]
                    if not asset['wells']:continue
                    asset['excluded_wells']=list(dict.fromkeys([*asset.get('excluded_wells',[]),name]))
                elif not asset.get('well_name') and asset.get('columns',{}).get('well'):
                    asset['excluded_wells']=list(dict.fromkeys([*asset.get('excluded_wells',[]),name]))
                assets.append(asset)
            pd['well_assets']=assets
            traditional=cfg.setdefault('traditional_prediction',{})
            traditional.get('applied_trends',{}).pop(name,None);traditional['wells']=[w for w in traditional.get('wells',[]) if w!=name]
            if traditional.get('analysis_well')==name:traditional['analysis_well']=''
        workflow=cfg.setdefault('rock_physics',{}).setdefault('workflow',{})
        drafts=[workflow.get('draft',{}),*workflow.get('schemes',[])]
        for draft in drafts:
            if draft.get('well')!=name:continue
            if 'curve' not in record:draft['well']=''
            else:
                for binding in draft.get('bindings',{}).values():
                    if binding.get('curve')==record['curve']:binding['curve']=''
        workflow.setdefault('live',{})['enabled']=False
        effects['messages'].append('暂停岩石物理自动预览，请核对输入后重新开启')
    elif record.get('batch'):
        section=cfg['data'] if record['batch']=='训练井文件' else cfg['well_prediction']
        fields=('measurement_files','measurement_imports') if record['batch']=='实测压力点' else ('well_files','well_imports')
        for field in fields:section[field]=[p for p in section.get(field,[]) if key(p)!=target]
    else:raise ValueError('这个节点是分组，不是可移除的数据对象')
    if record.get('seismic_source') or record.get('extra_volume') or record.get('result') in ('seismic_volume','seismic_trial'):
        ws['section_views']=[r for r in ws.get('section_views',[]) if key(r['source'])!=target]
        if key(ws.get('map',{}).get('source',''))==target:ws['map'].update(source='',sections=[])
    # Saved comparison preferences must not resurrect removed project objects.
    compare=ws.get('well_seismic',{});preferences=[compare.get('common',{}),*compare.get('wells',{}).values()]
    if record.get('relation_id') or record.get('well_time_depth'):
        for pref in preferences:
            if pref.get('relation')==record.get('relation_id') or record.get('well_time_depth') and pref is compare.get('wells',{}).get(record.get('well')):pref['relation']=None
    if record.get('seismic_source') or record.get('extra_volume'):
        for pref in preferences:pref['sources']={p:v for p,v in pref.get('sources',{}).items() if key(p)!=target}
    if record.get('well') and not record.get('well_time_depth') and 'curve' not in record and 'asset' not in record:
        compare.get('wells',{}).pop(record['well'],None)
    if record.get('curve'):
        pref=compare.get('wells',{}).get(record.get('well'),{})
        pref['curves']=[n for n in pref.get('curves',[]) if n!=record['curve']]
        for source in pref.get('sources',{}).values():
            if source.get('pair')==record['curve']:source['pair']=''
    return cfg,effects


def snapshot(shell):
    w=shell.w;cfg=deepcopy(w.settings);cfg['workspace']=deepcopy(shell.workspace_settings())
    cfg.setdefault('project_data',{}).update(wells=deepcopy(w.library.wells),well_assets=deepcopy(w.catalog.assets),horizons=deepcopy(w.catalog.horizons),pressure_result=w.pressure_result.text().strip())
    cfg['seismic'].update(density_file=w.den_path.text().strip(),impedance_file=w.ip_path.text().strip())
    try:
        coefficients=[float(v.strip()) for v in w.coefficients.text().replace('，',',').split(',') if v.strip()]
        cfg['time_depth']=dict(method=w.td_method.currentText(),coefficients=coefficients,table_file=w.td_file.text().strip(),time_unit=w.td_unit.currentText(),time_convention=w.td_convention.currentText(),depth_unit=w.td_depth_unit.currentText())
        if not (coefficients if cfg['time_depth']['method']=='polynomial' else cfg['time_depth']['table_file']):cfg['time_depth']=unset_time_depth()
    except ValueError:pass # An unrelated unfinished editor must not block removal.
    cfg['traditional_prediction']=w.traditional.collect();cfg['rock_physics']=w.rock_physics.collect_state();cfg['basin_modeling']=w.basin_modeling.collect_state()
    return Project(w.project.path,cfg)


def apply_removal(shell,cfg,effects):
    """Called only after the new project has been written successfully."""
    w=shell.w;ws=cfg['workspace'];pd=cfg['project_data']
    inputs_changed=w.den_path.text().strip()!=cfg['seismic'].get('density_file','') or w.ip_path.text().strip()!=cfg['seismic'].get('impedance_file','')
    shell.results=deepcopy(ws.get('results',[]));shell.model_aliases=deepcopy(ws.get('model_aliases',{}))
    shell.time_depth_relations=deepcopy(ws.get('time_depth_relations',[]));shell.extra_volumes=deepcopy(ws.get('seismic_volumes',[]))
    shell.well_seismic_state=deepcopy(ws.get('well_seismic',{}));shell.plane_attributes=deepcopy(ws.get('plane_attributes',[]));shell.section_views=deepcopy(ws.get('section_views',[]))
    if effects.get('plane_attribute'):
        for panel in shell.workspace.all_maps():panel.remove_plane_path(effects['path'])
    if effects.get('plane_map_view'):shell.workspace.remove_plane_map(effects['plane_map_view'])
    if effects.get('section_view'):
        shell.workspace.map.paths.pop(effects['section_view'],None);shell.workspace.remove_section(effects['section_view']);shell.workspace.map.draw_map(preserve=True)
    w.library.wells=deepcopy(pd['wells']);w.catalog.assets=deepcopy(pd['well_assets']);w.catalog.horizons=deepcopy(pd['horizons'])
    for edit,value in ((w.bundle_path,ws.get('well_model','')),(w.seismic_bundle,ws.get('seismic_model','')),(w.refit_cv,ws.get('refit_cv','')),
        (w.den_path,cfg['seismic'].get('density_file','')),(w.ip_path,cfg['seismic'].get('impedance_file','')),(w.pressure_result,pd.get('pressure_result',''))):
        edit.blockSignals(True);edit.setText(value);edit.blockSignals(False)
    if effects['clear_draft']:w.coefficients.clear();w.td_file.clear()
    w.refresh_seismic_time_depth_choices(ws.get('seismic_time_depth_id',''))
    w.slices.horizon_entries=effects['layers']
    if w.slices.horizon_entries:w.slices.rebuild_horizon_controls();w.slices.redraw()
    else:w.slices.clear_horizon()
    if effects['spatial']:
        shell.curve_viewer.reset();w.rock_physics.stop()
        w.slices.wells_id=None;w.slices.pending_wells=None;w.slices.well_path=None;w.slices.last_well=None;w.slices.well_combo.clear();w.slices.curve_combo.clear();w.slices.refresh_display()
    if effects['well'] and not any(well['name']==effects['well'] for well in pd['wells']):
        w.traditional.applied_trends.pop(effects['well'],None)
    if effects['well']:
        w.rock_physics.populate(cfg.get('rock_physics',{}))
        w.traditional.populate(cfg)
    if effects.get('basin_well'):
        w.basin_modeling.populate(cfg.get('basin_modeling',{}))
    if effects['batch']:
        panel={'训练井文件':w.train_files,'预测井文件':w.well_prediction.log_files,'实测压力点':w.well_prediction.point_files}[effects['batch']]
        section=cfg['data'] if effects['batch']=='训练井文件' else cfg['well_prediction']
        first,second=('measurement_files','measurement_imports') if effects['batch']=='实测压力点' else ('well_files','well_imports')
        panel.set_files(section.get(second,[]),section.get(first,[]),active=True)
    path=effects['path']
    def matches(value):return bool(value and path and str(w.project.resolve(value)).casefold()==path)
    view_only=bool(effects.get('section_view') or effects.get('plane_attribute'))
    if not view_only and matches((shell.workspace.map.open_config or {}).get('path','')):
        for ident in list(shell.workspace.sections):shell.workspace.remove_section(ident)
        shell.workspace.map.paths={}
    for documents in (shell.workspace.traditional_documents,shell.workspace.rock_physics_documents,shell.workspace.basin_modeling_documents):
        for key in list(documents):
            if matches(key):
                sub=documents.pop(key);shell.workspace.area.removeSubWindow(sub);sub.deleteLater()
    if not view_only and matches(w.slices.result_dir.text()):
        w.slices.shutdown();w.slices.reset_display();w.slices.view=None;w.slices.remote=False;w.slices.result_dir.clear();w.slices.canvas.figure.clear();w.slices.canvas.draw_idle()
    if not view_only and matches(w.charts.directory.text()):
        w.charts.history=w.charts.history.iloc[:0];w.charts.pressures=w.charts.pressures.iloc[:0];w.charts.folds=w.charts.folds.iloc[:0]
        w.charts.reference_points=None;w.charts.directory.clear();w.charts.redraw()
    if inputs_changed:w.invalidate_seismic_geometry()
    w.catalog.refresh();w.library.refresh()
    shell.signature=None;shell.map_signature=None;shell.refresh_tree()
