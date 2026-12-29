
import argparse

from utils import Config, Request, requests
from engine import Engine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default = "config.yaml")
    a = ap.parse_args()
    cfg = Config.load(a.config)
    engine = Engine(cfg)
    for i, r in enumerate(requests):
        query = Request(i, r)
        engine.add_query(query)
    outputs = engine.get_results()
    for request in outputs:
        print(request.rid, request.output_text, request.spec, request.rate, request.reason)

if __name__ == "__main__":
    main()
