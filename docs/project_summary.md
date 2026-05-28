# Project Summary

This project demonstrates an end-to-end energy market analytics workflow for PJM battery arbitrage research. It combines real PJM Day-Ahead and Real-Time LMP data with load, weather, gas, and generation mix features to forecast hourly RT-DA spreads.

The modeling workflow compares baseline, linear, and tree-based machine learning models under leakage-controlled time-series validation. Tuned models are evaluated with monthly expanding-window walk-forward validation to approximate how forecasts would perform in a live research setting.

Out-of-sample predictions feed a constrained battery dispatch backtest that tracks state of charge, charge/discharge decisions, degradation cost, net revenue, trading hours, win rate, and drawdown. The Streamlit dashboard presents the final saved results, model comparisons, battery strategy diagnostics, scenario analysis, and an experimental custom-data pipeline runner.

The project is intended for portfolio demonstration, research, and education. It is not a production trading system.
