"""Command line entry point.

Three commands, in the order you should use them:

    calibrate   fit sigma against your own forecast history
    backtest    replay settled markets with that sigma
    price       price a single question against a live forecast
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, datetime, timezone

from weather_edge import backtest as bt
from weather_edge.calibration import bias_f, fit_horizon_sigma, load_history
from weather_edge.markets import parse_market
from weather_edge.pricing import HorizonSigma, fair_probability
from weather_edge.strategy import StrategyConfig


def cmd_calibrate(args: argparse.Namespace) -> int:
    samples = load_history(args.history)
    model, r2 = fit_horizon_sigma(samples, n_bins=args.bins)
    bias = bias_f(samples)

    print(f"samples            {len(samples)}")
    print(f"mean signed error  {bias:+.2f} F")
    print(f"sigma(h) = {model.base_f:.3f} * sqrt(1 + h / {model.scale_hours:.1f})")
    print(f"fit R^2            {r2:.3f}")
    print()
    for h in (12, 24, 48, 72, 120, 168):
        print(f"  sigma at {h:>4}h  {model.sigma_f(h):.2f} F")
    print()
    if r2 < 0.5:
        print("WARNING: R^2 below 0.5. Error does not grow with the assumed shape.")
        print("Do not trade on this fit.")
    if abs(bias) > 1.0:
        print(f"WARNING: forecast is biased by {bias:+.2f} F. Correct it before pricing.")
    print("Set these in your environment:")
    print(f"  WEATHER_EDGE_SIGMA_BASE_F={model.base_f:.4f}")
    print(f"  WEATHER_EDGE_SIGMA_SCALE_HOURS={model.scale_hours:.4f}")
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    markets = bt.load_markets(args.markets)
    sigma = HorizonSigma(base_f=args.sigma_base, scale_hours=args.sigma_scale)
    config = StrategyConfig(min_edge=args.min_edge)

    result = bt.run(markets, sigma_model=sigma, config=config, starting_bankroll_usd=args.bankroll)

    print(f"markets priced     {len(result.predictions)}")
    print(f"trades taken       {result.n_trades}")
    print(f"skipped            {result.skipped}")
    if result.n_trades:
        print(f"hit rate           {result.hit_rate:.1%}")
        print(f"staked             ${result.total_staked_usd:,.2f}")
        print(f"pnl                ${result.total_pnl_usd:,.2f}")
        print(f"roi on stake       {result.roi:+.1%}")
        print(f"bankroll           ${result.starting_bankroll:,.2f} -> ${result.ending_bankroll:,.2f}")

    cal = result.calibration()
    if cal:
        print()
        print(f"brier              {cal['brier']:.4f}")
        print(f"base rate brier    {cal['base_rate_brier']:.4f}")
        print(f"skill vs base rate {cal['skill_vs_base_rate']:+.1%}")
        if cal["skill_vs_base_rate"] <= 0:
            print()
            print("The model does not beat predicting the base rate.")
            print("Any profit shown above is variance, not edge.")
        print()
        print("reliability")
        print(f"  {'bucket':>12}  {'n':>5}  {'predicted':>9}  {'realised':>8}")
        for row in cal["reliability"]:
            bucket = f"{row['bin_low']:.1f}-{row['bin_high']:.1f}"
            print(
                f"  {bucket:>12}  {row['n']:>5}  {row['predicted']:>9.3f}  {row['realised']:>8.3f}"
            )
    return 0


def cmd_price(args: argparse.Namespace) -> int:
    settle = date.fromisoformat(args.date)
    terms = parse_market(args.question, settle)
    if terms is None:
        print("Could not parse that question into unambiguous terms.", file=sys.stderr)
        print("Needs a known city, one temperature threshold, and a direction.", file=sys.stderr)
        return 2

    from weather_edge.config import Settings
    from weather_edge.forecast import TomorrowIO

    settings = Settings.from_env()
    source = TomorrowIO(settings.tomorrow_io_api_key)
    now = datetime.now(timezone.utc)

    forecast = source.daily(terms.city, terms.settle_date, now)
    if forecast is None:
        print("No forecast available.", file=sys.stderr)
        return 1

    fair = fair_probability(
        forecast=forecast,
        threshold_f=terms.threshold_f,
        statistic=terms.statistic,
        side=terms.side,
        sigma_model=settings.sigma,
    )

    print(f"city        {terms.city}")
    print(f"settles     {terms.settle_date} ({terms.timezone})")
    print(f"statistic   {terms.statistic.value}")
    print(f"threshold   {terms.threshold_f:.1f} F, {terms.side.value}")
    print(f"forecast    high {forecast.high_f:.1f} F, low {forecast.low_f:.1f} F")
    print(f"lead time   {forecast.lead_time_hours:.1f} h")
    print(f"sigma       {settings.sigma.sigma_f(forecast.lead_time_hours):.2f} F")
    print(f"fair YES    {fair:.3f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="weather-edge", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_cal = sub.add_parser("calibrate", help="fit sigma against forecast history")
    p_cal.add_argument("--history", required=True, help="CSV: lead_time_hours,forecast_f,actual_f")
    p_cal.add_argument("--bins", type=int, default=6)
    p_cal.set_defaults(func=cmd_calibrate)

    p_bt = sub.add_parser("backtest", help="replay settled markets")
    p_bt.add_argument("--markets", required=True)
    p_bt.add_argument("--sigma-base", type=float, required=True)
    p_bt.add_argument("--sigma-scale", type=float, required=True)
    p_bt.add_argument("--min-edge", type=float, default=0.05)
    p_bt.add_argument("--bankroll", type=float, default=1000.0)
    p_bt.set_defaults(func=cmd_backtest)

    p_price = sub.add_parser("price", help="price one question against a live forecast")
    p_price.add_argument("question")
    p_price.add_argument("--date", required=True, help="settlement date, YYYY-MM-DD")
    p_price.set_defaults(func=cmd_price)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
