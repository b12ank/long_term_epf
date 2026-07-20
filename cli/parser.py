import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="Electricity Price Forecasting Pipeline")
    parser.add_argument("--pipeline", required=True,
                        help="Pipeline to run: sync_dataset, train, production")
    parser.add_argument("--config",
                        help="Path to YAML config file (overrides default configs/<pipeline>.yaml)")
    parser.add_argument("--model", nargs="+", default=None,
                        help="Model(s) to run (default: all)")
    parser.add_argument("--dataset", nargs="+", default=None,
                        help="Dataset(s): dayahead, realtime, all (default: all)")
    parser.add_argument("--predict_date", type=str, default=None,
                        help="Cutoff date for production mode, e.g. 2026-06-30")
    parser.add_argument("--cpu", action="store_true", default=None,
                        help="Force CPU")
    return parser.parse_known_args()
