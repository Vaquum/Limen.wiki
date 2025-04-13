The package consists of four core "modules": 

- `Data` for data extraction
- `Features` for feature engineering
- `Experiment` for model training experimentation
- `Backtest` for backtesting the best model from the experiment

These can be thought of as steps in a sequence and are intended to be used in a sequence. The output of each step in the sequence provides required inputs for the following step.

Simply put, `Data` returns data, which `Features` takes as its input. `Features` returns data, which `Experiment` takes as its input. `Experiment` returns a predictor, which `Backtest` takes as its input. 

To go from having no data to having backtested the best performing model/s, everything except the single-file model is self-contained within this modular workflow.

More can be learned about single-file models [here](https://github.com/Vaquum/Loop/wiki/Single%E2%80%90File-Model).

