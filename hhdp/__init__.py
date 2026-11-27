"""Hafen & Home demand planning suite (hhdp).

Modules
-------
data      load / merge / clean the weekly sales + price data, data-quality checks
promo     reference prices, promotion detection, uplift vs. break-even analysis
models    the five forecasting methods (naive, SES, trend, seasonal, price/ARIMAX)
backtest  rolling-origin evaluation (MAPE, bias) and method selection
"""

HORIZON = 13          # weeks forecast for the buying meeting / submission
SEASON = 52           # weekly seasonality
