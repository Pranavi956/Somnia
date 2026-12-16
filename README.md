# Somnia
https://pranavi956-somnia-app-wkhh5g.streamlit.app/

A 1D CNN (trained from scratch, no pretrained models) that predicts the sleep stage
(Wake, N1, N2, N3 or REM) for every 30-second window of an EEG recording. Dashboard built with Streamlit.

**Dataset:** Sleep-EDF Expanded (PhysioNet). The notebook downloads 10 subjects (about 500 MB, not the
full 8 GB archive). That gives several thousand labelled 30-second windows (requirement: at least 1000);
the notebook prints the exact count.

## How the model sees the data
1. Each 30 s EEG window is converted to a frequency spectrum (60 bins, 0.5-30 Hz).
2. The spectrum is standardised within the night (removes person-to-person differences).
3. Each sample also includes the 2 windows before and 2 after it (sleep stages last for minutes).
4. A 1D CNN reads this (60 frequencies x 5 windows) and outputs one of 5 stages.

## Run it
```bash
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows PowerShell
pip install -r requirements.txt
jupyter notebook SleepSens_Training.ipynb    # run all cells (downloads data, trains, saves model/)
streamlit run app.py
```

## Using the app
- **Demo night:** a real recorded night from a person the model never saw. Drag the slider to any moment.
- **Upload a recording:** an `.edf` file (choose the EEG channel; frontal channels like Fpz-Cz work best)
  or a `.csv` / `.txt` with one column of EEG values plus its sampling rate. Needs at least 2.5 minutes.

## Files
- `SleepSens_Training.ipynb` - download data, train, evaluate, save model
- `model_def.py` - the network in code; app.py uses it if the saved model was made by a newer Keras
- `signal_utils.py` - preprocessing shared by notebook and app (so they always match)
- `app.py` - Streamlit dashboard (demo night or upload your own Sleep-EDF recording)
- `.streamlit/config.toml` - app colours (keep this folder next to `app.py`)
- `model/` - created by the notebook (`sleepsens.keras`, `metrics.json`, `demo_night.npz`)

## Notes
- Train/val/test are split by subject, so test accuracy is honest.
- N1 is the hardest stage (rare, and similar to Wake and N2).
- Educational prototype, not a medical device.
