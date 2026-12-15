import argparse

from pathlib import Path
from engine import Engine
from common import Config

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default = "config.yaml")
    a = ap.parse_args()
    cfg = Config.load(a.config)
    engine = Engine(cfg)
    for _ in range(engine.queries):
        engine.process_query()
