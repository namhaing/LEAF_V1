"""E002 data path: every Vietnamese session is kept and no value comes from the future."""

import numpy as np
import pandas as pd

from fmleaf.data.panel import align_to_vn_calendar
from fmleaf.data.targets import add_log_return_targets, drop_missing_targets, mask_multi_session_targets
from fmleaf.data.validators import check_one_session_target

CAL = pd.Series(pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]))


def _sources():
    vn30 = pd.DataFrame({"date": CAL, "vn30_close": [1., 2., 3., 4., 5.], "vn30_volume": [1., 1., 1., 1., 1.]})
    # Abroad: closed on 01-04; 01-06 is a day Vietnam does not trade.
    d = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-05", "2024-01-06"])
    vix = pd.DataFrame({"date": d, "vix": [10., 11., 99., 12.]})
    hsi = pd.DataFrame({"date": d, "hsi_close": [100., 101., 999., 102.], "hsi_logret": [.1, .2, .3, .4]})
    return vn30, vix, hsi


def test_foreign_holiday_uses_last_past_value():
    vn30, vix, hsi = align_to_vn_calendar(CAL, *_sources())
    assert len(vix) == len(hsi) == len(vn30) == len(CAL)
    assert vix["vix"].tolist() == [10, 11, 11, 99, 12]          # 01-04 keeps 01-03, not 01-05
    assert hsi["hsi_close"].tolist() == [100, 101, 101, 999, 102]
    assert hsi["hsi_logret"].tolist() == [.1, .2, 0, .3, 0]


def test_changing_the_future_does_not_change_the_past():
    vn30, vix, hsi = _sources()
    a = align_to_vn_calendar(CAL, vn30, vix, hsi)
    vix.loc[2:, "vix"] = -1
    hsi.loc[2:, ["hsi_close", "hsi_logret"]] = -1
    b = align_to_vn_calendar(CAL, vn30, vix, hsi)
    for x, y in zip(a, b):
        pd.testing.assert_frame_equal(x.iloc[:3], y.iloc[:3])


def _panel(missing):
    df = pd.DataFrame({"date": CAL, "ticker": "A", "Close": [10., 11., 12., 13., 14.]})
    return add_log_return_targets(df[~df["date"].isin(pd.to_datetime(missing))], horizons=(1,))


def test_target_over_a_suspension_is_removed():
    df, n = mask_multi_session_targets(_panel(["2024-01-04"]), CAL)
    out = drop_missing_targets(df)
    assert n == 1
    assert out["date"].dt.day.tolist() == [2, 5]
    np.testing.assert_allclose(out["y_return_1d"], np.log([11 / 10, 14 / 13]))
    assert check_one_session_target(out, CAL, n).passed


def test_validator_catches_dropped_sessions():
    assert not check_one_session_target(_panel(["2024-01-04"]), CAL, 0).passed
    assert check_one_session_target(_panel([]), CAL, 0).passed
