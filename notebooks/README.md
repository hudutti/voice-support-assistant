Jupyter notebooks (outputs are saved, so they render on GitHub). Run with the project's `.venv`.

- 01_spectrograms.ipynb: spectrograms, noise, band-pass, fingerprint robustness (uses app/audio/dsp.py)
- 02_intent_baseline_vs_transformer.ipynb: TF-IDF vs MiniLM embeddings vs fine-tuned DistilBERT
- 03_stt_wer.ipynb: TODO (see evals/eval_wer.py for the script version)

Note: torch is the CPU build; for it use `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
