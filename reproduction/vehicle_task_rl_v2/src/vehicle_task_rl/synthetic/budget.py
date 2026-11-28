"""Cumulative UTC budgets. Unclean intervals count conservatively until recovery."""
import json
import math
import time
from pathlib import Path

class RunBudget:
    def __init__(self,path:Path,limit_seconds:float):
        if not math.isfinite(limit_seconds) or limit_seconds<=0:raise ValueError('invalid budget limit')
        self.path=Path(path);self.limit=float(limit_seconds)
        self.state=json.loads(self.path.read_text(encoding='utf-8')) if self.path.exists() else {'limit_seconds':self.limit,'elapsed_seconds':0.,'session_start_utc':None,'sessions':0}
        if self.state['limit_seconds']!=self.limit:raise ValueError('budget limit changed')
        if not math.isfinite(self.state['elapsed_seconds']) or self.state['elapsed_seconds']<0:raise ValueError('invalid elapsed budget')
    def _write(self):
        self.path.parent.mkdir(parents=True,exist_ok=True);temporary=self.path.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.state,sort_keys=True,indent=2,allow_nan=False),encoding='utf-8');temporary.replace(self.path)
    def begin_session(self):
        now=time.time()
        if self.state['session_start_utc'] is not None:self.state['elapsed_seconds']+=max(0.,now-self.state['session_start_utc'])
        self.state['session_start_utc']=now;self.state['sessions']+=1;self._write()
    def elapsed_seconds(self):
        start=self.state['session_start_utc']
        return self.state['elapsed_seconds']+(max(0.,time.time()-start) if start is not None else 0.)
    def expired(self):return self.elapsed_seconds()>=self.limit
    def close_session(self):
        self.state['elapsed_seconds']=self.elapsed_seconds();self.state['session_start_utc']=None;self._write()
