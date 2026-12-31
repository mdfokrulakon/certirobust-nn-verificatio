# CertiRobust: Formal Robustness Verification of Neural Networks

Can any perturbation of at most epsilon (L-infinity) change a network's prediction?
This project trains three small Fashion-MNIST classifiers (standard, PGD adversarial,
IBP certified) and answers that with attacks and formal verification.

| Method | Sound | Complete |
|---|---|---|
| PGD attack | finds counterexamples only | no |
| IBP | yes | no |
| CROWN (linear relaxation) | yes | no |
| MILP (HiGHS, big-M) | yes | yes, within the time limit |

Soundness is up to floating-point and solver tolerances. CROWN and IBP are
implemented from scratch in NumPy.

**Data:** [Fashion-MNIST](https://www.kaggle.com/datasets/zalando-research/fashionmnist)

## Run
```bash
pip install -r requirements.txt
kaggle datasets download -d zalando-research/fashionmnist -p data --unzip
pytest -q
python -m src.train
python -m src.evaluate
```

## Output
`reports/results.csv` and `reports/robustness.png`. MILP counts cover only the
first 20 test images; other columns cover the first 500.

## Limitations
Small fully connected networks only; MILP does not scale to large models.
