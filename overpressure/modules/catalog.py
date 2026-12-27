"""Business modules and their existing document pages, independent of Qt."""
from dataclasses import dataclass


PAGE_KEYS = (
    'well_curves',        # 0: 井曲线
    'training',           # 1: 模型训练
    'time_depth',         # 2: 时深关系
    'well_prediction',    # 3: 井预测与验证
    'charts',             # 4: 成果图表
    'seismic_prediction', # 5: 三维地震预测
    'seismic_slices',     # 6: 地震切片
    'traditional',        # 7: 传统压力预测
    'rock_physics',       # 8: 岩石物理建模
    'basin_modeling',     # 9: 1D盆地模拟
)
PAGE_INDEX = {key: idx for idx, key in enumerate(PAGE_KEYS)}
DATA_TAB_KEYS = ('wells', 'seismic', 'horizons')
DATA_TAB_INDEX = {key: idx for idx, key in enumerate(DATA_TAB_KEYS)}


def resolve_page(target) -> int:
    """Resolve a page key ('rock_physics', 'basin_modeling', ...) or legacy integer index."""
    if isinstance(target, int) and not isinstance(target, bool):
        if 0 <= target < len(PAGE_KEYS):
            return target
        raise IndexError(f'页面索引越界：{target}')
    if isinstance(target, str) and target in PAGE_INDEX:
        return PAGE_INDEX[target]
    raise KeyError(f'未知页面标识：{target!r}')


def resolve_data_tab(tab) -> int | None:
    """Resolve a data-dialog tab key ('wells', 'seismic', 'horizons') or legacy integer index."""
    if tab is None:
        return None
    if isinstance(tab, int) and not isinstance(tab, bool):
        if 0 <= tab < len(DATA_TAB_KEYS):
            return tab
        raise IndexError(f'数据标签页索引越界：{tab}')
    if isinstance(tab, str) and tab in DATA_TAB_INDEX:
        return DATA_TAB_INDEX[tab]
    raise KeyError(f'未知数据标签页标识：{tab!r}')


@dataclass(frozen=True)
class ModuleSpec:
    key: str
    title: str
    pages: tuple[int, ...]
    commands: tuple[str, ...] = ()
    page_keys: tuple[str, ...] = ()


MODULES = (
    ModuleSpec('training', '模型训练', (PAGE_INDEX['training'],), ('train', 'cross-validate', 'refit'), ('training',)),
    ModuleSpec('traditional', '传统压力预测', (PAGE_INDEX['traditional'],), ('traditional-trend', 'traditional-predict'), ('traditional',)),
    ModuleSpec('wells', '井预测与验证', (PAGE_INDEX['well_prediction'],), ('predict-wells',), ('well_prediction',)),
    ModuleSpec('seismic', '三维地震预测', (PAGE_INDEX['seismic_prediction'],), ('predict-seismic',), ('seismic_prediction',)),
    ModuleSpec('rock_physics', '岩石物理建模', (PAGE_INDEX['rock_physics'],), (), ('rock_physics',)),
    ModuleSpec('basin_modeling', '1D盆地模拟', (PAGE_INDEX['basin_modeling'],), ('basin-run',), ('basin_modeling',)),
    ModuleSpec('results', '成果查看', (PAGE_INDEX['well_curves'], PAGE_INDEX['charts'], PAGE_INDEX['seismic_slices']), ('prepare-seismic-view',), ('well_curves', 'charts', 'seismic_slices')),
)


def module_for_page(index):
    resolved = resolve_page(index)
    return next((module for module in MODULES if resolved in module.pages), None)
