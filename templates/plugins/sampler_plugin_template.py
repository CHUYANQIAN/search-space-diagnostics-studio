SAMPLER_NAME = "MySampler"


def sample(search_space, n_samples, random_seed=None, history=None, config=None):
    import numpy as np

    rng = np.random.default_rng(random_seed)
    rows = []
    for sample_id in range(int(n_samples)):
        row = {"sample_id": sample_id}
        for name, spec in search_space.items():
            kind = spec.get("type")
            if kind in {"categorical", "choice"}:
                values = spec.get("values", [])
                row[name] = values[int(rng.integers(0, len(values)))]
            elif kind in {"int", "integer"}:
                row[name] = int(rng.integers(int(spec["low"]), int(spec["high"]) + 1))
            else:
                row[name] = float(rng.uniform(float(spec["low"]), float(spec["high"])))
        rows.append(row)
    return rows
