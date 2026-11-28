from dataclasses import dataclass
import pandas as pd

@dataclass(frozen=True)
class LocationMatch:
    status: str
    location_id: str | None = None
    lon: float | None = None
    lat: float | None = None
    method: str = ''

@dataclass(frozen=True)
class Template:
    template_id: str
    task_type: str
    business_subtype: str
    required_category: str
    origin_id: str
    destination_id: str
    requirement_source: str
    minimum_tonnage: float
    origin_lon: float
    origin_lat: float
    destination_lon: float
    destination_lat: float
    frequency: int

@dataclass(frozen=True)
class TemplateBundle:
    templates: tuple[Template, ...]
    retained_orders: pd.DataFrame
    excluded_orders: pd.DataFrame
    pending_addresses: pd.DataFrame
    source_hashes: dict[str,str]

@dataclass(frozen=True)
class AuditReport:
    passed: bool
    issues: tuple[str,...]
    warnings: tuple[str,...]
    summary: dict[str,object]
    fingerprint: str
