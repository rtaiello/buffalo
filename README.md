<div align="center">

# Buffalo: A Practical Secure Aggregation Protocol for Buffered Asynchronous Federated Learning

![Inria](https://img.shields.io/badge/-INRIA-red)
![Eurecom](https://img.shields.io/badge/-EURECOM-blue) <br>
[![Conference](https://img.shields.io/badge/ACM%20CODASPY-2025-red)](https://doi.org/10.1145/3714393.3726498)
[![ePrint](https://img.shields.io/badge/IACR%20ePrint-2025%2F574-blue)](https://eprint.iacr.org/2025/574)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

## Description
Official code for the paper **[Buffalo: A Practical Secure Aggregation Protocol for Buffered Asynchronous Federated Learning](https://doi.org/10.1145/3714393.3726498)**, ACM CODASPY 2025, by Riccardo Taiello, Clémentine Gritti, Melek Önen and Marco Lorenzi. A preprint is on [IACR ePrint 2025/574](https://eprint.iacr.org/2025/574).

Buffalo is a secure aggregation protocol for *buffered* asynchronous federated learning (FedBuff). It protects the individual client updates while the server aggregates them as they arrive.

## Repository structure
| Folder | Content |
|---|---|
| [`olympia/`](olympia) | Protocol simulations, based on the [Olympia](https://github.com/uvm-plaid/olympia) secure-aggregation simulator. Buffalo is implemented in `agent/Ours*.py`; the baselines are Bonawitz, Bell, Stevens and Shamir. Each protocol has a config in `config/*.yaml`. |
| [`flsim/`](flsim) | Asynchronous FL training experiments with FedAvg and FedBuff on CIFAR-10, CelebA, Sent140 and REPLACE-BG, built on Meta's [FLSim](https://github.com/facebookresearch/FLSim). The configs are in `conf/`. |
| [`rlwe_sa/`](rlwe_sa) | RLWE-based secure aggregation library, also available as [rtaiello/rlwe_sa](https://github.com/rtaiello/rlwe_sa). |

## How to run
**Protocol simulations (Olympia)**
```bash
cd olympia
pip install -r requirements.txt
python olympia.py -c ours.yaml   # Buffalo; other configs: bonawitz.yaml, bell.yaml, stevens.yaml, shamir.yaml, ...
# run without -c to choose a protocol interactively
```

**FL training experiments (FLSim)**
```bash
cd flsim/FLSim && pip install -e . && cd ../src
python cifar10_example.py --config-file ../conf/cifar10_fed_buff.json
```

## Cite this work
```bibtex
@inproceedings{taiello2025buffalo,
  title     = {Buffalo: A Practical Secure Aggregation Protocol for Buffered Asynchronous Federated Learning},
  author    = {Taiello, Riccardo and Gritti, Cl{\'e}mentine and {\"O}nen, Melek and Lorenzi, Marco},
  booktitle = {Proceedings of the Fifteenth ACM Conference on Data and Application Security and Privacy (CODASPY '25)},
  pages     = {197--208},
  year      = {2025},
  publisher = {ACM},
  doi       = {10.1145/3714393.3726498}
}
```

## License
Original code is released under the [MIT License](LICENSE). Some folders contain third-party code under its own licence:
- `flsim/FLSim`: BSD 3-Clause, Meta Platforms, Inc.
- `olympia/`: MIT, UVM PLAID.
- `rlwe_sa/rlwe_sa/cc/shell_encryption`: Apache 2.0, Google LLC.
