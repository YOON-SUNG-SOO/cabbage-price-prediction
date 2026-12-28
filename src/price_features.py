"""05번 노트북의 feature 생성 로직 (거래일 기준 1-step ahead).

가격일 t의 가격 feature에는 t-1까지의 가격만 사용한다.
모든 함수는 입력을 수정하지 않고 새 DataFrame을 반환한다.

입력은 04번 결과와 같은 형식이며, `일자`는 datetime, 행은 거래일 단위다.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

DATE_COL = "일자"
PRICE_COL = "평균가(원/10kg)"

PRICE_LAGS = (1, 2, 3, 6, 12, 24)
PRICE_ROLL_WINDOWS = (6, 12, 24)
MOMENTUM_WINDOWS = {"단기": 6, "중기": 24}
WEATHER_WINDOWS = (7, 14, 30)
WARM_UP_TRADING_DAYS = 24

WEATHER_STAT_SUFFIXES = (
    "평균기온_{n}일평균(°C)",
    "최고기온_{n}일최고(°C)",
    "최저기온_{n}일최저(°C)",
    "평균기온_{n}일표준편차",
    "강수량_{n}일누적_관측합(mm)",
    "강수량_{n}일최대1일(mm)",
    "강수일수_{n}일(>=1mm)",
    "건조일수_{n}일(<1mm)",
    "평균풍속_{n}일평균(m/s)",
    "평균습도_{n}일평균(%)",
    "고온일수_{n}일(>=30C)",
    "저온일수_{n}일(<0C)",
)
WEATHER_RAW_COLS = (
    "작형기상_평균기온(°C)",
    "작형기상_최저기온(°C)",
    "작형기상_최고기온(°C)",
    "작형기상_일강수량(mm)",
    "작형기상_평균풍속(m/s)",
    "작형기상_평균습도(%)",
    "작형기상_연속건조일수",
    "작형기상_연속강수일수",
)
WEATHER_QC_VARS = ("기온", "강수", "풍속", "습도")
SPLIT_YEAR_MAP = {2021: "train", 2022: "train", 2023: "train", 2024: "valid", 2025: "test"}


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """`월`, 연중일 sin/cos, 이전 거래일과의 달력 간격을 추가한다."""
    out = df.copy()
    out["월"] = out[DATE_COL].dt.month
    angle = 2 * np.pi * out[DATE_COL].dt.dayofyear / 365.25
    out["연중일_sin"] = np.sin(angle)
    out["연중일_cos"] = np.cos(angle)
    out["이전거래일_경과일수"] = out[DATE_COL].diff().dt.days
    return out


def price_feature_names(
    lags: Sequence[int] = PRICE_LAGS,
    windows: Sequence[int] = PRICE_ROLL_WINDOWS,
    momentum: dict[str, int] = MOMENTUM_WINDOWS,
) -> list[str]:
    return (
        [f"가격_lag_{lag}거래일" for lag in lags]
        + [f"가격_{w}거래일{stat}" for w in windows for stat in ("평균", "표준편차")]
        + [f"가격_{name}모멘텀_{w}" for name, w in momentum.items()]
    )


def add_price_features(
    df: pd.DataFrame,
    lags: Sequence[int] = PRICE_LAGS,
    windows: Sequence[int] = PRICE_ROLL_WINDOWS,
    momentum: dict[str, int] = MOMENTUM_WINDOWS,
) -> pd.DataFrame:
    """거래일 기준 lag, rolling 평균·표준편차, 모멘텀을 추가한다.

    rolling과 모멘텀은 `shift(1)`한 가격으로 계산해 당일 가격이 섞이지 않는다.
    `momentum`의 창은 모두 `windows`에 있어야 한다.
    """
    if not df[DATE_COL].is_monotonic_increasing:
        raise ValueError("일자 오름차순으로 정렬된 데이터가 필요합니다.")

    out = df.copy()
    price = out[PRICE_COL].astype(float)
    for lag in lags:
        out[f"가격_lag_{lag}거래일"] = price.shift(lag)

    previous = price.shift(1)
    for w in windows:
        out[f"가격_{w}거래일평균"] = previous.rolling(w).mean()
        out[f"가격_{w}거래일표준편차"] = previous.rolling(w).std()

    for name, w in momentum.items():
        mean = out[f"가격_{w}거래일평균"]
        out[f"가격_{name}모멘텀_{w}"] = (previous - mean) / mean
    return out


def add_weather_qc_features(
    df: pd.DataFrame, windows: Sequence[int] = WEATHER_WINDOWS
) -> pd.DataFrame:
    """창별로 4개 기상 변수 중 가장 낮은 coverage와 유효지점비율을 추가한다."""
    out = df.copy()
    for w in windows:
        coverage = [f"작형기상_{v}_{w}일coverage" for v in WEATHER_QC_VARS]
        out[f"기상_최소coverage_{w}일"] = out[coverage].min(axis=1)
        counts = [f"작형지점_{v}_{w}일_유효지점수" for v in WEATHER_QC_VARS]
        out[f"기상_최소유효지점비율_{w}일"] = out[counts].div(out["대표지점수"], axis=0).min(axis=1)
    return out


def assign_split(df: pd.DataFrame) -> pd.DataFrame:
    """연도 기준으로 train/valid/test를 배정한다."""
    out = df.copy()
    out["split"] = out[DATE_COL].dt.year.map(SPLIT_YEAR_MAP)
    unmapped = int(out["split"].isna().sum())
    if unmapped:
        raise ValueError(f"SPLIT_YEAR_MAP에 없는 연도가 {unmapped}행 있습니다.")
    return out


def feature_columns() -> list[str]:
    """모델 feature 열 이름 (순서 고정)."""
    weather_rolling = [
        f"작형기상_{suffix.format(n=w)}" for w in WEATHER_WINDOWS for suffix in WEATHER_STAT_SUFFIXES
    ]
    weather_qc = ["작형지점_일자료품질통과율"] + [
        f"기상_최소{stat}_{w}일" for w in WEATHER_WINDOWS for stat in ("coverage", "유효지점비율")
    ]
    return (
        ["요일", "작형", "월", "연중일_sin", "연중일_cos", "이전거래일_경과일수"]
        + price_feature_names()
        + list(WEATHER_RAW_COLS)
        + weather_rolling
        + weather_qc
    )


def build_feature_table(raw: pd.DataFrame) -> pd.DataFrame:
    """04번 결과로부터 05번의 최종 학습용 표를 만든다."""
    df = raw.sort_values(DATE_COL).reset_index(drop=True)
    df = add_calendar_features(df)
    df = add_price_features(df)
    df = add_weather_qc_features(df)
    df = assign_split(df)

    columns = [DATE_COL, PRICE_COL, "split"] + feature_columns()
    final = df.iloc[WARM_UP_TRADING_DAYS:][columns].reset_index(drop=True)
    final[DATE_COL] = final[DATE_COL].dt.strftime("%Y-%m-%d")
    return final
