import json
import math
import re
import unicodedata
from pathlib import Path
from .schema import LocationMatch

def normalize_address(value):
    return re.sub(r'\s+','',unicodedata.normalize('NFKC',str(value))).replace('#','号')

class LocationIndex:
    def __init__(self,candidates):self.candidates=candidates
    def resolve(self,address):
        key=normalize_address(address)
        if not key or key.lower() in ('nan','none'):return LocationMatch('invalid')
        # This is the only reviewed legacy composite-name conversion.
        match=re.fullmatch(r'切割中心([A-Za-z0-9]+)跨',key)
        if match:key=f'切割中心/切割{match[1]}跨'
        found=self.candidates.get(key,[])
        unique={(p[0],p[1],p[2]) for p in found}
        if len(unique)>1:return LocationMatch('ambiguous')
        if not found:return LocationMatch('unmapped')
        p=sorted(found)[0];return LocationMatch('matched',p[0],p[1],p[2],p[3])

def build_location_index(node_json:Path):
    candidates={}
    def add(names,identifier,point,method):
        try:lon,lat=float(point['lon']),float(point['lat'])
        except (KeyError,TypeError,ValueError):return
        if not(math.isfinite(lon) and math.isfinite(lat) and -180<=lon<=180 and -90<=lat<=90):return
        for name in names:
            key=normalize_address(name)
            if key:candidates.setdefault(key,[]).append((identifier,lon,lat,method))
    for top in json.loads(Path(node_json).read_text(encoding='utf-8')):
        name=str(top.get('loc_name','')).strip();center=top.get('center_location') or {}
        if not center:
            points=top.get('locations') or []
            valid=[p for p in points if all(k in p and math.isfinite(float(p[k])) for k in ('lon','lat'))]
            if valid:center={k:sum(float(p[k]) for p in valid)/len(valid) for k in ('lon','lat')}
        add((name,),f'_TOP_/{name}',center,'parent_center')
        for child in top.get('children') or []:
            child_name=str(child.get('loc_name','')).strip();points=child.get('locations') or []
            if points:add((child_name,f'{name}/{child_name}',name+child_name),f'{name}/{child_name}',points[0],'child_first_coordinate')
    return LocationIndex(candidates)
