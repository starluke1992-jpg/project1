# 真实数据回测结果

（结果待填写）

## 怎么复现

```bash
pip install -r requirements.txt
python tools/fetch_real_data.py --out data_real          # 下载并构建数据，首次约 30–60 分钟，之后读缓存
python run_backtest.py --data data_real --out output_real/improved --start 2008-01-01 --benchmarks IF ES --mix-bench IF ES --sweep
python run_backtest.py --data data_real --out output_real/original --start 2008-01-01 --benchmarks IF ES --original
python run_backtest.py --data data_real --out output_real/put --start 2008-01-01 --benchmarks IF ES --hedge put
python tools/compare_runs.py 改进版=output_real/improved 原版=output_real/original 期权保护=output_real/put \
    --window 2020-07-31 2026-12-04 --window 2009-01-01 2020-07-30
```

需要能访问 `query1.finance.yahoo.com`、`query2.finance.yahoo.com`、`fc.yahoo.com`、`stock2.finance.sina.com.cn`。
行情数据不入库（`.gitignore` 已排除 `data_real/`），各品种的来源、拼接日期和代理质量见生成的 `data_real/DATA_NOTES.md`，
本次运行的副本在 `results_real/DATA_NOTES.md`。
