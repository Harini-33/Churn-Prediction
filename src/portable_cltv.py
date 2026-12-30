"""Version-independent inference for the exported CLTV random forest."""
import gzip
import json

import numpy as np


class PortableCLTV:
    def __init__(self, path):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            model = json.load(stream)
        self.numeric = model["numeric"]
        self.mean = np.asarray(model["mean"])
        self.scale = np.asarray(model["scale"])
        self.categorical = model["categorical"]
        self.categories = model["categories"]
        self.dropped = model["dropped"]
        self.trees = [
            (np.asarray(t["left"]), np.asarray(t["right"]),
             np.asarray(t["feature"]), np.asarray(t["threshold"]),
             np.asarray(t["value"]))
            for t in model["trees"]
        ]

    def predict(self, frame):
        numeric = (frame[self.numeric].to_numpy(dtype=float) - self.mean) / self.scale
        encoded = [
            frame[column].eq(category).to_numpy(dtype=float)
            for column, categories, dropped in zip(
                self.categorical, self.categories, self.dropped)
            for index, category in enumerate(categories) if index != dropped
        ]
        features = np.column_stack([numeric, *encoded]).astype(np.float32)
        predictions = np.zeros(len(frame), dtype=np.float64)
        rows = np.arange(len(frame))
        for left, right, feature, threshold, value in self.trees:
            nodes = np.zeros(len(frame), dtype=np.int64)
            active = left[nodes] != -1
            while active.any():
                current = nodes[active]
                go_left = features[rows[active], feature[current]] <= threshold[current]
                nodes[active] = np.where(go_left, left[current], right[current])
                active = left[nodes] != -1
            predictions += value[nodes]
        return predictions / len(self.trees)
