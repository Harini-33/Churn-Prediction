"""Export the trusted local CLTV pipeline without scikit-learn tree pickles."""
import gzip
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from portable_cltv import PortableCLTV

ROOT = Path(__file__).resolve().parents[1]


def main():
    model = joblib.load(ROOT / "models/cltv_regressor_local.joblib")
    prep = model.named_steps["preprocessor"]
    scaler = prep.named_transformers_["num"]
    encoder = prep.named_transformers_["cat"]
    columns = {name: list(cols) for name, _, cols in prep.transformers_
               if name in ("num", "cat")}
    forest = model.named_steps["regressor"]
    payload = {
        "numeric": columns["num"],
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "categorical": columns["cat"],
        "categories": [c.tolist() for c in encoder.categories_],
        "dropped": [int(i) if i is not None else -1 for i in encoder.drop_idx_],
        "trees": [],
    }
    for estimator in forest.estimators_:
        tree = estimator.tree_
        payload["trees"].append({
            "left": tree.children_left.tolist(),
            "right": tree.children_right.tolist(),
            "feature": tree.feature.tolist(),
            "threshold": tree.threshold.tolist(),
            "value": tree.value[:, 0, 0].tolist(),
        })
    path = ROOT / "models/cltv_forest.json.gz"
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as stream:
        json.dump(payload, stream, separators=(",", ":"), default=lambda x: x.item())
    frame = pd.read_excel(ROOT / "Telco_customer_churn.xlsx")
    expected = model.predict(frame[columns["num"] + columns["cat"]])
    actual = PortableCLTV(path).predict(frame)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-8)
    print(f"Verified {len(actual)} CLTV predictions. Max difference {np.max(np.abs(actual - expected)):.3g}")


if __name__ == "__main__":
    main()
