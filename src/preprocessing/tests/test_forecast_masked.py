import json
from copy import deepcopy

import numpy as np
import pytest

from preprocessing.forecast_masked import mask_metrics,accepted,minute_summary_masked,linear_features,add_masks,MaskedDataset
from preprocessing.forecast_coverage_sensitivity import record_grid
from forecasting.representation_features import minute_summary


def test_local_gap_is_allowed_but_recent_or_long_missing_data_are_not():
    mask=np.ones(180,bool)
    mask[20:22]=False
    assert accepted(mask_metrics(mask))
    mask[20:24]=False
    assert not accepted(mask_metrics(mask))
    mask[:]=True
    mask[-1]=False
    assert not accepted(mask_metrics(mask))


def test_full_history_is_numerically_consistent_with_original_features():
    logs=np.random.default_rng(42).normal(size=(180,22,7)).astype(np.float32)
    np.testing.assert_array_equal(minute_summary_masked(logs,np.ones(180,bool)),minute_summary(logs))


def test_masked_values_never_affect_features_and_time_is_not_compressed():
    t=(np.arange(24)+.5)/12
    logs=np.broadcast_to(t[:,None,None]*3+2,(24,22,7)).copy()
    valid=np.ones(24,bool);valid[[2,3,15]]=False
    original=minute_summary_masked(logs,valid)
    logs[~valid]=np.nan
    np.testing.assert_array_equal(minute_summary_masked(logs,valid),original)
    np.testing.assert_allclose(original[:,308:],3,atol=1e-6)
    values=linear_features(logs,valid)
    np.testing.assert_allclose(values[7:],3,atol=1e-12)


def test_global_fraction_cannot_hide_a_bad_minute():
    mask=np.ones(180,bool);mask[12:17]=False
    assert mask.mean()>.9
    assert not accepted(mask_metrics(mask))


def test_future_quality_does_not_change_past_inputs_or_unknown_labels():
    rec=dict(start=0,end=3600,n_samples=3600*256,phase=0,id='toy',
             flat_blocks=[],oob_blocks=[],warm_blocks=[0])
    before=add_masks(rec,record_grid(rec,[],5,15),5)
    changed=deepcopy(rec)
    changed['oob_blocks']=list(range(240,250))  # begins at t=1200
    after=add_masks(changed,record_grid(changed,[],5,15),5)
    earlier=before['t']<=1200
    for name in ('mask95','mask90','mask80'):
        np.testing.assert_array_equal(before['masks'][name][earlier],after['masks'][name][earlier])
    np.testing.assert_array_equal(before['target'],after['target'])
    assert np.all(after['target'][after['t']>=2700]==-1)
    assert np.any(after['masks']['mask90'] & (after['target']==-1))


def test_inspection_rows_are_blocked_from_default_training_reader(tmp_path):
    rows=[dict(ri=0,t=900,split='coverage',target=1)]*2
    (tmp_path/'plan.json').write_text(json.dumps(dict(rows=rows,smoke_row_ids=[0])))
    (tmp_path/'source_records.json').write_text(json.dumps([dict(id='toy',start=0,phase=0)]))
    (tmp_path/'blocks').mkdir()
    valid=np.ones(180,bool);valid[30:32]=False
    logs=np.ones((180,22,7));logs[~valid]=np.nan
    np.savez(tmp_path/'blocks/toy.npz',logs=logs,valid=valid)
    ds=MaskedDataset(tmp_path)
    with pytest.raises(ValueError,match='Coverage-only'):
        ds.get(0)
    with pytest.raises(ValueError,match='Coverage-only'):
        ds.get(1,inspection_only=True)
    x,mask,target=ds.get(0,inspection_only=True)
    assert x.shape==(180,22,7) and target==1 and mask.sum()==178
    x[:]=999
    assert np.isnan(ds.get(0,inspection_only=True)[0][~mask]).all()
