# EdgeSense ML: fault detection for industrial pumps

**A pump-fault detector built from raw vibration and motor-current signals, tested on 6 real public datasets, with the
failures measured and reported, not hidden.**

**[▶ Live dashboard](https://edgesense-dashboard.onrender.com/dashboard/)** · [Quick demo](https://edgesense-ml.streamlit.app/) · [Pipeline details](PIPELINE.md) · [Real-data results](README_REAL_DATA.md) ·
Team project with the edge-cloud gateway: [Riya-337/EdgeSense](https://github.com/Riya-337/EdgeSense)

## At a glance

| | |
|---|---|
| **Input** | 5 accelerometers + 3-phase motor current and voltage at 20 kHz, cut into 1-second windows |
| **Model** | Random Forest (200 trees) on 21 engineered features: vibration RMS, kurtosis, crest factor, band energies, spectral entropy, shaft-speed harmonics, bearing-fault bands, current unbalance, harmonic distortion and rotor-bar sidebands |
| **Real data** | Trained and scored on 6 public datasets: NLN-EMP, Cardiff pump faults, SKAB, UCI hydraulic, KAIST, MathWorks pump |
| **Key finding** | A model trained only on simulated data scores **ROC AUC 0.57** on real NLN-EMP pump data. Trained on real data with a per-operating-point healthy baseline: **0.87** |
| **Robustness fix** | Hum from neighbouring machines first made the model flag **99.9 %** of healthy windows as faults; noise augmentation cut that to **21.1 %** on unseen conditions |
| **Speed** | About 21 ms per window for feature extraction + prediction (laptop) |
| **Checks** | `test_pipeline.py` retrains, re-evaluates and asserts every number quoted in [PIPELINE.md](PIPELINE.md) matches the reports |

Every score is measured on test conditions the model never trained on (grouped cross-validation), and the weak spots
are reported next to the results: mild bearing-grease contamination and stator shorts are often missed, and a new pump
needs its own healthy baseline.

## Live dashboard

**[edgesense-dashboard.onrender.com/dashboard](https://edgesense-dashboard.onrender.com/dashboard/)** (free hosting: the
first visit after a quiet spell takes about a minute to wake up)

The team's interactive dashboard (FastAPI back end in `dashboard/server.py`, plain HTML/JavaScript front end) has four tabs:

- **Live Diagnosis:** pick a test waveform or upload a 12-column CSV, run the simulated-trained and the real NLN-EMP
  model side by side, and see why a window was flagged and its waveform and spectrum.
- **Edge-Cloud Monitoring:** routing decisions, latency and fallbacks from the decision engine, read from the
  recorded log in `data/decision_events.csv`.
- **Model Evaluation:** the evaluation reports, cross-source comparison and robustness results.
- **System & Limits:** what the system does and does not do.

On the hosted copy the edge container and the Azure model service are not running, so their live status shows as
offline; the monitoring tab shows the recorded run.

```bash
pip install -r dashboard/requirements.txt
uvicorn dashboard.server:app --port 8000        # then open http://localhost:8000/dashboard/
```

## Quick demo (Streamlit)

**[https://edgesense-ml.streamlit.app/](https://edgesense-ml.streamlit.app/)**

`demo/app.py` generates a **fresh** 1-second window for any fault, severity, speed and background hum (seeds never
used in training), scores it with `model.joblib`, and shows where the team's edge-cloud rule would run it
(cloud normally; edge above 100 ms latency, when the cloud is unreachable, or on a vibration emergency).

```bash
pip install -r demo/requirements.txt
streamlit run demo/app.py
```

**Try it online: [edgesense-ml.streamlit.app](https://edgesense-ml.streamlit.app/)** (no install; the first load can take a minute if the app was asleep).

## What I found

1. **Simulation alone does not transfer.** The simulated-data model flags every real healthy window (median
   P(fault) 0.93). Real healthy recordings from different sessions differ from each other about as much as mild faults
   differ from healthy, and the simulator has no session-to-session variation.
2. **Noise looked like a fault.** In the first version, neighbouring-machine hum appeared only in healthy data, and the
   model learned "hum = fault" (99.9 % false alarms on that variant). Adding random hum to every class fixed most of it,
   at a measured cost in mild-fault recall (grease contamination 53 % → 16 %).
3. **New pumps need a baseline.** Trained on the other sources and tested on one it never saw, balanced accuracy falls to
   0.48-0.84. Normalising each machine against its own healthy windows is what makes the real-data model work.

Full numbers, per-fault recall and stress tests: [PIPELINE.md](PIPELINE.md) and [README_REAL_DATA.md](README_REAL_DATA.md).

## How it fits into EdgeSense

```
 Pump sensors (vibration, current, voltage, 20 kHz)
            │  1-second windows
            ▼
 21 features (features.py) ──► Random Forest (model.joblib)       ← this repository
            │
            ▼
 Edge-cloud decision engine                                        ← team repository
   ├─ cloud latency ≤ 100 ms, no emergency ──► Azure VM model service
   └─ latency > 100 ms, timeout or emergency ──► local edge container (same model)
```

This repository is my part of the team project: the signal features, simulator, training, evaluation, robustness
work and real-data pipeline. The edge-cloud gateway (decision engine, model service, Docker and Azure deployment) was
built by my teammate [Ashi305](https://github.com/Ashi305) in [Riya-337/EdgeSense](https://github.com/Riya-337/EdgeSense).
The dashboard (`dashboard/`) was built by the team (Smaran Y, Ashi305 and me) and copied here from the team repository so
it can be hosted next to the models; `edgecloud/` is the team's decision engine it reads from.

## Quickstart

```bash
pip install -r requirements.txt
python3 test_pipeline.py                        # self-check, about 1 minute
python3 simulate_dataset.py --out simulated_features.csv
python3 train.py --csv simulated_features.csv   # model.joblib + report.json
python3 evaluate_robustness.py                  # stress test on fresh windows
python3 predict.py VIB.csv ELEC.csv             # one JSON line per 1-second window
```

Real-data training (downloads the public datasets): see [README_REAL_DATA.md](README_REAL_DATA.md).

## Files

| File | Purpose |
|---|---|
| `features.py` | the 21 features, windowing |
| `simulate_dataset.py` | pump simulator mirroring the NLN-EMP fault list, severities and speeds |
| `train.py`, `evaluate_robustness.py` | training and grouped cross-validation; stress test under hum |
| `predict.py` | CLI and importable `predict_window` for scoring raw signal files |
| `stream_nln_emp.py`, `real_sources.py`, `compare_models.py`, `train_real.py` | real-data pipeline and the synthetic-vs-real comparison |
| `test_pipeline.py` | end-to-end self-check |
| `demo/` | Streamlit demo |
| `model.joblib`, `model_real.joblib`, `report*.json` | trained models (scikit-learn 1.8.0) and evaluation reports |

## Tech stack

Python · NumPy · SciPy (signal processing) · pandas · scikit-learn · Streamlit

## License

MIT, see [LICENSE](LICENSE).
