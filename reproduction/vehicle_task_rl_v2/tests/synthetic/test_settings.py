from pathlib import Path
import pytest
from vehicle_task_rl.synthetic.settings import SyntheticSettings

def test_approved_settings(settings):
    assert settings.seed==20261004
    assert settings.handling_ranges=={'叉车':(10,25),'货车':(15,35),'牵引车':(20,45)}
    assert settings.output_root.is_relative_to(settings.project_root)

def test_reject_outside_output(tmp_path):
    import yaml
    source=Path(__file__).parents[2]/'configs/synthetic_data_v1.yaml'
    cfg=yaml.safe_load(source.read_text(encoding='utf-8'));cfg['output']='D:/unsafe'
    p=tmp_path/'bad.yaml';p.write_text(yaml.safe_dump(cfg),encoding='utf-8')
    with pytest.raises(ValueError,match='output'):SyntheticSettings.load(p)
