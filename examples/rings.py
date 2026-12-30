"""Learn two concentric rings from coordinates alone. Run after installing AXON from main."""
import math
import random
from pathlib import Path

import axon as ax


def rings(seed=42):
    rng = random.Random(seed)
    X, y = [], []
    for label, radius in (("inner", .55), ("outer", 1.15)):
        for _ in range(300):
            angle = rng.uniform(0, math.tau)
            r = rng.gauss(radius, .16)
            X.append([r*math.cos(angle), r*math.sin(angle)])
            y.append(label)
    return ax.Dataset(X, y, validation_size=.2, seed=seed)


def draw(model, data, accuracy, path):
    colors = {"inner": "#087e86", "outer": "#8344b3"}
    def xy(i):
        return 40 + i*5

    grid = [[(i-49.5)*.036, (49.5-j)*.036] for j in range(100) for i in range(100)]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 580 640" width="580">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" fill="#17243a" text-anchor="middle">',
           '<text x="290" y="28" font-size="21" font-weight="bold">AXON / Two rings</text>',
           '<rect x="40" y="40" width="500" height="500" fill="#f2eafa"/>']
    predictions = model.predict(grid)
    for j in range(100):
        start = None
        for i, label in enumerate(predictions[j*100:(j+1)*100] + [None]):
            if label == "inner" and start is None:
                start = i
            if label != "inner" and start is not None:
                svg.append(f'<rect x="{xy(start)}" y="{xy(j)}" width="{5*(i-start)}" height="5" fill="#d0f3ef"/>')
                start = None
    test = model.splits_["test"]
    for i, pred in zip(test, model.predict([data.X[i] for i in test])):
        x, y = data.X[i]
        color = colors[data.y[i]]
        edge = "white" if pred == data.y[i] else "#e53722"
        svg.append(f'<circle cx="{290+x*500/3.6:.1f}" cy="{290-y*500/3.6:.1f}" r="5" fill="{color}" stroke="{edge}" stroke-width="2"/>')
    svg.extend([f'<text x="290" y="568" font-size="18">{accuracy:.1%} accuracy on {len(test)} test points</text>',
                '<text x="290" y="594" font-size="14">Teal = inner · Purple = outer · Red outline = error</text>',
                '<text x="290" y="617" font-size="14">Background = prediction · Dots = true labels</text></g></svg>'])
    path.write_text("\n".join(svg), encoding="utf-8")


def main():
    data = rings()
    model = ax.Classifier([16, 8], seed=42)
    model.fit(data, epochs=300, patience=15, min_delta=.001)
    accuracy = model.evaluate()["accuracy"]
    print(model.summary())
    print(f"Trained {len(model.history_)} epochs, restored epoch {model.best_epoch_}")
    print(f"Test accuracy: {accuracy:.1%}")
    draw(model, data, accuracy, Path("rings.svg"))


if __name__ == "__main__":
    main()
