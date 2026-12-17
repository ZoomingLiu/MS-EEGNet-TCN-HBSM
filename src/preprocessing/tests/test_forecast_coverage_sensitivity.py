import numpy as np

from preprocessing.forecast_coverage_sensitivity import record_grid, partition_feasibility


def record(id="r", start=0, duration=7200):
    return dict(id=id, start=start, end=start + duration, n_samples=duration * 256,
                phase=round(-start * 256) % 1280, flat_blocks=[], oob_blocks=[], warm_blocks=[0])


def test_future_boundary_and_unknown_do_not_become_negatives():
    r = record(duration=3600)
    e = dict(record="r", onset=2100, offset=2140)
    g = record_grid(r, [(0, e)], 10, 10)
    by_t = {t: i for i, t in enumerate(g["t"])}
    assert not g["masks"]["strict"][by_t[600]]
    assert g["masks"]["strict"][by_t[630]]
    assert g["target"][by_t[1470]] == 0
    assert g["target"][by_t[1500]] == 1
    assert not g["masks"]["strict"][by_t[2100]]
    quiet = record_grid(r, [], 10, 10)
    assert quiet["target"][by_t[2970]] == 0
    assert quiet["target"][by_t[3000]] == -1


def test_history_quality_is_causal_and_recovery_depends_on_history_length():
    r = record()
    r["oob_blocks"] = [200]  # 1000--1005 s
    r["warm_blocks"] = [0, 201]  # recovery warmup 1005--1010 s
    g10 = record_grid(r, [], 10, 10)
    g15 = record_grid(r, [], 15, 10)
    at = lambda g, t, stage="strict": bool(g["masks"][stage][g["t"] == t][0])
    assert at(g10, 990)  # future quality does not filter today's prediction
    assert at(g10, 1020, "flat_only") and not at(g10, 1020)
    assert at(g10, 1620) and not at(g15, 1620)
    assert at(g15, 1920)


def test_event_in_unusable_previous_record_still_excludes_postictal_history():
    r = record(start=2300)
    events = [(0, dict(record="previous", onset=2100, offset=2140))]
    grid = record_grid(r, events, 10, 10)
    assert not np.any(grid["masks"]["strict"] & (grid["t"] < 6340))
    assert np.all(grid["target"][grid["target"] >= 0] == 0)


def test_multiple_onsets_are_positive_but_not_one_independent_event():
    grid = record_grid(record(), [(0, dict(record="r", onset=2000, offset=2020)),
                                  (1, dict(record="r", onset=2050, offset=2070))], 10, 10)
    i = np.flatnonzero(grid["t"] == 1500)[0]
    assert grid["target"][i] == 1 and grid["event"][i] == -1 and grid["multiple"][i]


def test_many_windows_from_one_event_do_not_satisfy_two_event_training_rule():
    records = [record(str(i), start=i * 10000) for i in range(3)]
    grids = {i: dict(masks={"strict": np.ones(40, bool)},
                    event=np.r_[np.full(20, -1), np.full(20, i)],
                    target=np.r_[np.zeros(20, int), np.ones(20, int)]) for i in range(3)}
    assert partition_feasibility(records, grids, "strict", 10)["eligible"]
    for g in grids.values():
        g["event"][20:] = 0
    assert not partition_feasibility(records, grids, "strict", 10)["eligible"]
