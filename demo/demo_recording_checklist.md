# Demo recording checklist

## Before recording
- [ ] NASA files in `data/raw/`; `run_training.py` finished **without** the SYNTHETIC warning
- [ ] `run_evaluation.py` and `run_simulation_experiments.py` run; `documentation/results.md` rebuilt (`build_report.py`)
- [ ] `python -m pytest` passes (show the summary briefly if time allows)
- [ ] Dashboard opens with `streamlit run app.py`; no red SYNTHETIC banner
- [ ] Close notifications, e-mail and chat apps; hide personal browser bookmarks
- [ ] Screen resolution 1920×1080; browser zoom 90–100 %; terminal font ≥ 16 pt
- [ ] Editor open on the files used in scene 4
- [ ] Results numbers written on a note **taken from this run's** `model_comparison.csv`

## OBS Studio setup (free: https://obsproject.com)
1. Settings → Video: base and output resolution 1920×1080, 30 FPS.
2. Settings → Output: recording format **MP4** (or MKV, then File → Remux to MP4), encoder x264 or a hardware encoder.
3. Sources: **Display Capture** (or Window Capture for the browser), plus **Audio Input Capture** (microphone).
4. Test 20 s: check the audio level (peaks around −10 dB) and that the text is readable.
5. Optional: add an image source with your name and roll number for scene 1.

Alternatives: Windows **Xbox Game Bar** (Win + G), macOS **Screenshot app** (Cmd + Shift + 5), Linux **SimpleScreenRecorder**.

## During recording
- [ ] Follow `video_demo_script.md`; speak slowly
- [ ] Show the terminal output of a real script run
- [ ] In the simulation lab show: configure → start charging → pause → resume → reset → discharge → change load → warning → model comparison → export
- [ ] Mention that the simulated errors are not validated accuracy
- [ ] Quote only numbers visible on screen

## After recording
- [ ] Trim the start and end (OBS, Shotcut or Clipchamp)
- [ ] Optional: prepend or append `demo/supplementary_results_video.mp4` (made by `python scripts/create_demo_video.py`)
- [ ] Check the length (about 8–12 min), audio, readability and file size
- [ ] Save as `demo/final_demonstration.mp4` and add it to the submission
