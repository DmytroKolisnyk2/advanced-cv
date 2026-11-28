import argparse

from ownvlm.config import load_config
from ownvlm.train import train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()
    train(load_config(args.config, args.set), log=lambda message: print(message, flush=True))


if __name__ == "__main__":
    main()
