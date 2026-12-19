"""Train a scene and defer evaluation. The run.py CLI is also supported."""

from blockwise.cli import main

if __name__ == "__main__":
    main(train_only=True)
