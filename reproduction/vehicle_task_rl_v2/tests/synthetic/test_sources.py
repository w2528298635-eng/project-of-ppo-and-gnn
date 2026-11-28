import pytest
from vehicle_task_rl.synthetic.sources import read_dispatches,hash_inputs

def test_read_preserves_addresses_and_rows(monkeypatch,tmp_path,dispatch_rows):
    p=tmp_path/'fixture.xls';p.write_bytes(b'fixture')
    raw=dispatch_rows.drop(columns=['source_file','source_row'])
    monkeypatch.setattr('pandas.read_excel',lambda *a,**kw:raw.copy())
    r=read_dispatches((p,))
    assert r['起始地址'].tolist()==['A','A'] and r['送达地址'].tolist()==['B','B']
    assert r.source_row.tolist()==[2,3] and set(r.source_file)=={'fixture.xls'}

def test_missing_columns_fails(monkeypatch,tmp_path,dispatch_rows):
    p=tmp_path/'a.xls';p.write_bytes(b'fixture')
    monkeypatch.setattr('pandas.read_excel',lambda *a,**kw:dispatch_rows.drop(columns='送达地址'))
    with pytest.raises(ValueError,match='送达地址'):read_dispatches((p,))

def test_empty_sources_and_missing_file_fail(tmp_path):
    with pytest.raises(ValueError):read_dispatches(())
    with pytest.raises(FileNotFoundError):hash_inputs({'raw':tmp_path/'missing.xls'})
