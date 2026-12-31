"""Compare selection strategies on a copy of the Block 05 model in memory."""
import argparse
from pathlib import Path

import axon


def main(folder):
    net = axon.load(folder / "replay.ann")
    memory = axon.ReplayMemory(net, (folder / "replay.name").read_text().strip())
    query, label = [.7, .7], 2
    before = net.parameters()
    nearest = memory.select(query, label, k=2)
    ranked = memory.select(query, label, k=4, strategy="interference", candidates=4)
    assert net.parameters() == before
    print("Nearest IDs:", [s.id for s in nearest])
    for s in ranked:
        print(f"ID {s.id}  similarity={s.score:.5f}  gradient cosine={s.gradient_cosine}")
    loss, selected = memory.train_step(query, label, k=2, strategy="interference",
                                       candidates=4, lr=.01)
    assert selected == ranked[:2]
    print("Interference IDs:", [s.id for s in selected])
    print("Pre-update loss:", loss)
    print("One in-memory update. Checkpoint and Ket records unchanged.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="existing replay_memory.py directory")
    main(parser.parse_args().directory)
