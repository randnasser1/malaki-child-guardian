<p align="center"><img src="docs/malaki-logo.png" alt="Malaki logo" width="180"></p>

# Malaki: AI Child Guardian

Malaki (Arabic for "my angel") is an Android app and AI backend that helps parents protect children online. It flags conversations that look like grooming, tracks emotional wellbeing from journaling and music, and detects unusual changes in app-usage and listening behaviour. It reports all of this to a parent dashboard that explains *why* each alert was raised.

Graduation project, B.Sc. Artificial Intelligence and Data Science, Princess Sumaya University of Technology (2025–2026).

> **Demo video:** [watch the app walkthrough](https://drive.google.com/file/d/1smc9p2eB_FeDkE2_rVVBAmvLAcjCruMg/view?usp=sharing)

📄 **Full report:** [Malaki-GP2-report.pdf](docs/Malaki-GP2-report.pdf)

## Screenshots

| Parent dashboard | Risk alert with explanation | Behaviour analysis (TBATS) | Child home |
|---|---|---|---|
| <img src="docs/parent-dashboard.png" width="190"> | <img src="docs/risk-alert.png" width="190"> | <img src="docs/behaviour-analysis.png" width="190"> | <img src="docs/child-home.png" width="190"> |

## Results

| Model | Task | Data | Test result |
|---|---|---|---|
| RoBERTa-base (fine-tuned) | Grooming / predator conversation detection | PAN-2012 | **Accuracy 97.45%**; predator class precision 0.90, recall 0.91, F1 0.91 (n = 1,649; 224 predator) |
| BERT-base (fine-tuned) | Author profiling (adult vs. minor) | PAN-2013 + PAN-2014 | **Accuracy 91.79%**, F1 0.907 |
| Random Forest | Music mood from audio features | Spotify / ReccoBeats audio features | **Accuracy 93.07%**, weighted F1 0.932, macro F1 0.90 (n = 14,286) |
| DistilBERT (fine-tuned) | Multi-label emotion (28 classes) | GoEmotions | Micro F1 0.312, macro F1 0.279 |
| TBATS + residual / MAD scoring | Anomalies in daily music-mood and app-usage series | Synthetic 30-day series | Qualitative (see notebooks) |

The grooming test set is imbalanced (13.6% positive), so a model that always predicts "safe" would already reach 86.4% accuracy. That's why the table reports the predator class on its own: the model catches 91% of predatory conversations, and 90% of its alerts are correct and the full classification report is in [`predator_training.ipynb`](training/external_system/training/predator_training.ipynb). The emotion model is weak in absolute terms: GoEmotions has 28 fine-grained labels, and the app only uses its top emotions as soft signals, never for alerts.

<p align="center"><img src="docs/confusion-matrix.png" width="380" alt="Grooming detection confusion matrix on the test set"></p>

## Architecture

<p align="center"><img src="docs/pipeline.png" width="520" alt="Three-stage pipeline: on-device collection, backend inference, parent dashboard"></p>


```mermaid
flowchart LR
  subgraph Child phone
    A[Accessibility service<br/>messages] --> Q[(Room DB<br/>event queue)]
    M[Notification listener<br/>music] --> Q
    U[Usage stats<br/>app time] --> Q
    J[Journal + mood] --> Q
    W[Browser URLs] --> C[Content safety check]
  end
  Q -->|batched sync| B[FastAPI backend]
  B --> G[RoBERTa grooming]
  B --> P[BERT author profile]
  B --> E[DistilBERT emotions]
  B --> R[RF music mood]
  B --> T[TBATS anomaly detection]
  B --> F[(Firestore)]
  F --> D[Parent dashboard<br/>alerts + explanations]
  B -->|FCM push on HIGH risk| D
```

- **Message risk.** Each message gets a grooming probability. HIGH (≥ 0.65) and MEDIUM (≥ 0.40) results raise alerts, and HIGH also sends a push notification to the parent.
- **Explanations.** Alerts come with a short, rule-based reason that a parent can act on. We deliberately chose this over raw token-attribution scores (SHAP / Integrated Gradients), which are precise but hard for a non-technical parent to use.
- **Behaviour over time.** Daily music-mood and app-usage series are modelled with TBATS. Days whose residuals are unusually large, or that show a sustained negative drift, are flagged and combined into a single concern level.

## Repository layout

| Folder | What's in it |
|---|---|
| [`android/`](android) | Kotlin / Jetpack Compose app: child and parent modes, Firebase Auth, Room, background collectors |
| [`backend/`](backend) | FastAPI service: model inference, TBATS analysis, Firestore persistence, FCM notifications |
| [`training/`](training) | Data cleaning, synthetic data generation, and training notebooks for every model |

## Running it

**Backend** (Python 3.11)
```bash
cd backend
pip install -r requirements.txt
cp .env.example .env              # fill in your own keys
# put your Firebase service-account.json in backend/ (never commit it)
# put the trained models in backend/models/ (see Models below)
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

**Android**
1. Copy `android/secrets.properties.example` to `android/secrets.properties` and fill it in.
2. Add your own Firebase `google-services.json` to `android/app/`.
3. Open `android/` in Android Studio and run. The emulator reaches the backend at `10.0.2.2:8000`.

**Models.** Trained weights are not included in this repository. Reproduce them with the training notebooks, then place them where [`backend/app/inference.py`](backend/app/inference.py) expects them (paths are relative to `backend/`):
```
models/predator_roberta/best_model/
models/author_bert/best_model.pt
models/emotions_distilbert/best_model/
models/rf_music/random_forest_emotion_model.pkl  (+ feature_scaler.pkl, label_encoder.pkl, feature_columns.pkl)
```

## Data

No dataset is redistributed here. Get each one from its official source and follow its license:
- PAN-2012 Sexual Predator Identification (grooming detection)
- PAN-2013 / PAN-2014 Author Profiling (age)
- GoEmotions (emotions)
- Spotify / ReccoBeats audio features (music mood; collected with the crawler notebooks)

The behavioural time series used for TBATS are synthetic (see `training/internal_system/data_generation/`).

## Limitations and ethics

- **English only.** We planned Malaki for Arabic-speaking families, but no suitable Arabic grooming or author-profiling data existed, so all text models are English. Translation is not a real fix, because the signals that matter live in slang, dialect and tone. This gap is the motivation for my follow-up work on Arabic NLP.
- **Privacy.** Message text is sent to the backend for analysis and stored with the result. A production version should run the models on the device, or send only risk scores, and it needs clear consent from both parent and child.
- **Benchmark vs. reality.** PAN-2012 conversations are old and partly come from decoy operations, so performance on today's messaging apps would be lower.
- **Security.** Authentication is a prototype; it is not ready for real families.
- **Accessibility service.** Reading messages through the Accessibility API is intrusive and restricted on Google Play.

## Team

- **Rand Naser Mansour**
- **Noorallah Zaid Obaid**

Supervised by **Ms. Wasan Maaitah**, Department of Data Science, PSUT. With thanks to Dr. Mohammad Azzeh, Dr. Abdullah Aref and Dr. Tariq for technical guidance.
