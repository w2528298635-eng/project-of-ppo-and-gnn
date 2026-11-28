from dataclasses import replace

import pytest

from vehicle_task_rl.synthetic.day_split import build_template_pools
from vehicle_task_rl.synthetic.schema import Template


def template(i, category='叉车', ton=1., frequency=1):
    return Template(f't{i}', 'transport', 'delivery', category, f'o{i}', 'd',
                    'assigned_spec_proxy', ton, 121 + i * .001, 31, 121.1, 31, frequency)


def balanced_library():
    return tuple(replace(template(i), template_id=f'{c}-{i}', required_category=c,
                         origin_id=f'{c}-o{i}')
                 for c in ('叉车', '货车', '牵引车') for i in range(12))


def test_isolated_pools_and_declared_rare_layers():
    rows = balanced_library() + (replace(template(99, ton=2), business_subtype='rare'),)
    minutes = {t.template_id: float(i % 5) for i, t in enumerate(rows)}
    result = build_template_pools(rows, minutes, 7)
    ids = {s: {t.template_id for t in p} for s, p in result.pools.items()}
    assert not (ids['train'] & ids['validation'] or ids['train'] & ids['test'] or ids['validation'] & ids['test'])
    assert set.union(*ids.values()) == {t.template_id for t in rows}
    assert 't99' in ids['train'] and 't99' not in ids['validation'] | ids['test']
    assert ('叉车', 2., 'rare') in result.unsupported_layers
    assert result.summary['passed']
    assert build_template_pools(rows, minutes, 7) == result


def test_duplicate_key_and_missing_routes_fail_closed():
    rows = balanced_library()
    with pytest.raises(ValueError, match='duplicate'):
        build_template_pools(rows + (replace(rows[0], template_id='copy'),),
                             {t.template_id: 1. for t in rows}, 7)
    with pytest.raises(ValueError, match='route'):
        build_template_pools(rows, {}, 7)


def test_unevaluable_category_is_reported_not_split():
    rows = (template(0),) + tuple(template(i, '货车') for i in range(1, 13))
    result = build_template_pools(rows, {t.template_id: 1. for t in rows}, 1)
    assert not result.summary['passed']
    assert '叉车' in result.summary['missing_holdout_categories']


def test_specification_gate_precedes_soft_route_balance():
    # Regression: soft route optimization used to leave a feasible library
    # at 12.12pp specification disparity. Ignoring the hard gate must fail here.
    values = [(24, 4), (24, 4), (21, 0), (16, 5), (12, 1), (2, 3), (20, 3),
              (24, 2), (24, 3), (20, 0), (5, 0), (29, 6), (10, 1), (17, 4),
              (3, 2), (20, 0), (9, 6), (5, 4), (2, 2), (3, 5)]
    rows = tuple(template(i, ton=1. if i < 10 else 2., frequency=f)
                 for i, (f, _) in enumerate(values))
    minutes = {t.template_id: float(values[i][1]) for i, t in enumerate(rows)}
    result = build_template_pools(rows, minutes, 7)
    assert result.summary['passed'], result.summary['specification_gaps']
    assert result.summary['template_counts'] == {'train': 16, 'validation': 2, 'test': 2}
    assert sum(result.summary['frequency_totals'].values()) == 290
    ids = [t.template_id for pool in result.pools.values() for t in pool]
    assert len(ids) == len(set(ids)) == 20
    assert build_template_pools(rows, minutes, 7) == result
