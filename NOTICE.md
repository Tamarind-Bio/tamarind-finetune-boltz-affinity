# Third-party notices

This tool builds on the work below. A licence text that is checked into this repository sits in the path named in the last column. Code and weights that the Dockerfile downloads when the image is built are not stored here, and pip dependencies keep their own licence files.

The files Tamarind wrote in this repository are under the same licence as the project this tool ports, a verbatim copy of `third_party/Boltz2_affinity-LICENSE-MIT.txt` in the root `LICENSE`. Rows marked OPEN are licence questions nobody has answered.

| Component | Licence | Source | Notes |
|---|---|---|---|
| Boltz2_affinity (molecularinformatics/Boltz2_affinity) | MIT | https://github.com/molecularinformatics/Boltz2_affinity | licence text in `third_party/Boltz2_affinity-LICENSE-MIT.txt` |
| Boltz-2 weights and CCD mols (boltz-community/boltz-2 @ 6fdef46d) | MIT (Hugging Face model tag) | https://huggingface.co/boltz-community/boltz-2 | weights; not stored in this repository |
| `get_inputs.py` functions | written by Tamarind | tamarind-utils | vendored |
