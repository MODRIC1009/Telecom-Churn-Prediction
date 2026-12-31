"""Train the model used by both frontends. Retain the old forest for archival use."""
from threadpoolctl import threadpool_limits
from backend.train import train

if __name__ == "__main__":
    with threadpool_limits(limits=1):
        train()
