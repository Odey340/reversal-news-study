"""Map filing acceptance times to the first trading day whose close comes after them."""
import numpy as np
import pandas as pd


def close_times(days):
    """New York close for each trading day: 4 pm, or 1 pm on the usual half days."""
    days = pd.DatetimeIndex(days)
    thu4 = (days.month == 11) & (days.dayofweek == 4) & (days.day >= 23) & (days.day <= 29)
    xmas = (days.month == 12) & (days.day == 24)
    # July 3 is a half day only when July 4 is itself a weekday holiday.
    july = (days.month == 7) & (days.day == 3) & (days.dayofweek <= 3)
    return days + pd.to_timedelta(np.where(thu4 | xmas | july, 13, 16), unit="h")


def trading_day_index(accepted_ny, days):
    """Index of the first day whose close is at or after acceptance; len(days) if none."""
    return np.searchsorted(close_times(days).values.astype("datetime64[ns]"),
                           pd.DatetimeIndex(accepted_ny).values.astype("datetime64[ns]"), side="left")
