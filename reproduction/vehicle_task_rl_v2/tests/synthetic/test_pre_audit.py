from dataclasses import replace
from vehicle_task_rl.synthetic.templates import build_templates
from vehicle_task_rl.synthetic.audit import audit_templates,write_template_bundle

def test_audit_checks_raw_address_not_builder_flag(dispatch_rows,location_index,vehicles,road,settings):
    b=build_templates(dispatch_rows,location_index,vehicles,road,settings)
    bad=b.retained_orders.copy();bad.loc[0,'origin_address']='假的地址'
    report=audit_templates(replace(b,retained_orders=bad),dispatch_rows,vehicles,road,settings)
    assert not report.passed and any('source' in x for x in report.issues)

def test_insufficient_templates_do_not_write_approved_library(dispatch_rows,location_index,vehicles,road,settings,tmp_path):
    b=build_templates(dispatch_rows,location_index,vehicles,road,settings)
    report=audit_templates(b,dispatch_rows,vehicles,road,settings)
    assert not report.passed and any('coverage' in x for x in report.issues)
    write_template_bundle(b,report,tmp_path)
    assert (tmp_path/'audit_before.json').exists() and not (tmp_path/'templates.jsonl').exists()

def test_approved_library_survives_exact_float_csv_roundtrip(dispatch_rows,location_index,vehicles,road,settings,tmp_path):
    from vehicle_task_rl.synthetic.generation import load_approved_templates
    from vehicle_task_rl.synthetic.schema import TemplateBundle
    s=replace(settings,minimum_templates_per_type=0)
    b=build_templates(dispatch_rows,location_index,vehicles,road,s)
    rows=b.retained_orders.copy();rows.loc[0,'origin_lon']=121.62914843211541
    # A valid audit is checked first; the serialization contract then uses a sensitive float.
    report=audit_templates(b,dispatch_rows,vehicles,road,s)
    assert report.passed
    b=replace(b,retained_orders=rows)
    from vehicle_task_rl.synthetic.audit import bundle_fingerprint
    report=replace(report,fingerprint=bundle_fingerprint(b))
    write_template_bundle(b,report,tmp_path)
    loaded,_=load_approved_templates(tmp_path,s)
    assert loaded==b.templates
