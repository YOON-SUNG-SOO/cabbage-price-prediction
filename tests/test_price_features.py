import numpy as np
import pandas as pd
import pytest

from src.price_features import (
    PRICE_COL,
    add_calendar_features,
    add_price_features,
    add_weather_qc_features,
    assign_split,
    price_feature_names,
)

SMALL = {"lags": (1, 3), "windows": (3,), "momentum": {"단기": 3}}


def make_prices(n: int = 12) -> pd.DataFrame:
    """가격이 100, 110, 120, ...인 가짜 거래일 데이터."""
    return pd.DataFrame(
        {
            "일자": pd.bdate_range("2023-01-02", periods=n),
            PRICE_COL: [100 + 10 * i for i in range(n)],
        }
    )


def test_lag_uses_previous_trading_rows():
    out = add_price_features(make_prices(), **SMALL)
    assert np.isnan(out.loc[0, "가격_lag_1거래일"])
    assert out.loc[5, "가격_lag_1거래일"] == 140
    assert out.loc[5, "가격_lag_3거래일"] == 120


def test_rolling_and_momentum_match_hand_calculation():
    out = add_price_features(make_prices(), **SMALL)
    # 5행의 직전 3거래일 가격: 120, 130, 140
    assert out.loc[5, "가격_3거래일평균"] == pytest.approx(130)
    assert out.loc[5, "가격_3거래일표준편차"] == pytest.approx(10)
    assert out.loc[5, "가격_단기모멘텀_3"] == pytest.approx((140 - 130) / 130)


def test_no_leakage_from_current_or_future_prices():
    """t행 이후의 가격을 바꿔도 t행까지의 가격 feature는 그대로여야 한다."""
    original = make_prices()
    changed = original.copy()
    changed.loc[6:, PRICE_COL] = 99_999
    cols = price_feature_names(**SMALL)

    before = add_price_features(original, **SMALL).loc[:6, cols]
    after = add_price_features(changed, **SMALL).loc[:6, cols]

    pd.testing.assert_frame_equal(before, after)


def test_unsorted_dates_are_rejected():
    with pytest.raises(ValueError):
        add_price_features(make_prices().iloc[::-1], **SMALL)


def test_input_is_not_modified():
    df = make_prices()
    snapshot = df.copy()
    add_price_features(df, **SMALL)
    pd.testing.assert_frame_equal(df, snapshot)


def test_calendar_gap_counts_weekend():
    out = add_calendar_features(make_prices())
    # 2023-01-06(금) 다음 거래일은 01-09(월)
    assert out.loc[5, "이전거래일_경과일수"] == 3
    assert out.loc[5, "월"] == 1


def test_weather_qc_takes_worst_variable():
    row = {"대표지점수": 4}
    for var, coverage, count in zip(("기온", "강수", "풍속", "습도"), (1.0, 0.8, 0.9, 0.95), (4, 4, 3, 2)):
        row[f"작형기상_{var}_7일coverage"] = coverage
        row[f"작형지점_{var}_7일_유효지점수"] = count
    out = add_weather_qc_features(pd.DataFrame([row] * 10), windows=(7,))
    assert out.loc[0, "기상_최소coverage_7일"] == pytest.approx(0.8)
    assert out.loc[0, "기상_최소유효지점비율_7일"] == pytest.approx(0.5)


def test_split_by_year_and_unknown_year_fails():
    dates = pd.to_datetime(["2023-12-29", "2024-01-02", "2025-01-02"] * 4)
    assert list(assign_split(pd.DataFrame({"일자": dates}))["split"][:3]) == ["train", "valid", "test"]
    with pytest.raises(ValueError):
        assign_split(pd.DataFrame({"일자": pd.to_datetime(["2026-01-02"] * 10)}))
