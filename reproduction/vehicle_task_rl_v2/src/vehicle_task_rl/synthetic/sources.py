"""Read-only extraction; source service/finish timestamps are never model durations."""
import hashlib
import sys
from pathlib import Path
import pandas as pd

REQUIRED_COLUMNS=('订单号','业务大类','业务小类','起始地址','送达地址','车辆编号','车辆类型','车辆规格','申请时间','备注')

def hash_inputs(paths):
    return {str(k):hashlib.sha256(Path(p).read_bytes()).hexdigest() for k,p in sorted(paths.items())}

def ensure_xlrd():
    try:import xlrd
    except ImportError:
        sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'.deps/xls_reader'))
        import xlrd
    if xlrd.__version__!='2.0.1':raise RuntimeError('xlrd 2.0.1 is required for the frozen XLS reader')

def read_dispatches(paths):
    if not paths:raise ValueError('no source paths')
    ensure_xlrd();frames=[]
    for path in paths:
        path=Path(path)
        if not path.is_file():raise FileNotFoundError(path)
        f=pd.read_excel(path,sheet_name='分派',engine='xlrd',dtype=str,keep_default_na=False)
        f.columns=[str(x).strip() for x in f.columns]
        missing=set(REQUIRED_COLUMNS)-set(f.columns)
        if missing:raise ValueError(f'missing columns: {sorted(missing)}')
        if f.columns.duplicated().any():raise ValueError('duplicate columns')
        # Preserve address strings as recorded. Normalization occurs only in the resolver.
        f=f.fillna('');f['source_file']=path.name;f['source_row']=range(2,len(f)+2);frames.append(f)
    return pd.concat(frames,ignore_index=True)
