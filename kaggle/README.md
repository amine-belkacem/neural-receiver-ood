# Running on Kaggle

The heavy simulations run in Kaggle notebooks with a GPU. Each milestone has a
ready-to-import notebook here, generated from the `.py` file of the same name
so the code is reviewable in the repository.

| Notebook | Milestone | Output to bring back |
|---|---|---|
| `j0_env_check.ipynb` | J0: versions, GPU, coded-link sanity check, blocks/s vs batch size | `j0_env.json` -> `results/j0_env.json` |

## Steps

1. kaggle.com -> **Create -> New Notebook**, then **File -> Import Notebook** and pick the `.ipynb`.
2. Right panel, **Settings**: Accelerator **GPU**, Internet **On**.
3. **Run All**.
4. Download the JSON from the **Output** panel and put it in `results/`.

The notebooks are self-contained: they install the pinned Sionna version and
need nothing else from the repository.

## Reference point

`j0_env_check.py` on my laptop CPU (4 threads, Sionna 2.2.0, torch 2.15 CPU),
reduced sizes: 168-187 LDPC (1024,512) blocks/s. At that rate one BLER point
at 10^-3 (about 10^5 blocks) takes 10-15 minutes, which is why everything
beyond unit tests runs on the GPU.
