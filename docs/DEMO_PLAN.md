# In-class demo (5 minutes)

| Time | Who | What |
|---|---|---|
| 0:00-0:30 | Zeina | The question: what region is this dish from? Three data types. |
| 0:30-1:15 | Abdul | The model and the ablation chart: text carries the signal, fusion below Baseline B. |
| 1:15-3:30 | Perry | **Live demo.** Run `harness` on `personal_test.zip`, then upload one fresh phone photo of a dish plus its ingredients through `predict_multimodal()`, show region + confidence, then switch to `modalities=["text","tabular"]` to show the photo's effect. |
| 3:30-4:30 | Nico, Harrison | Public vs. personal gap and one confident mistake (photo, true region, predicted region). |
| 4:30-5:00 | Harrison | Distribution-shift lesson and what we would do next. |

(Swap names to match who actually presents.)

## Before class
- Open the Colab (or laptop) notebook and run the model-loading cell so CLIP and MiniLM are already downloaded.
- Have `personal_test.zip` and 2 spare phone photos on the laptop and on a USB stick.
- Run the demo once at the classroom projector resolution.

## Backup plan if the live run fails
1. Pre-recorded screen capture (about 90 seconds) of the same steps; keep the file local, not streamed.
2. Screenshots of `outputs/personal/personal_predictions.csv` and `public_vs_personal.csv`, already pasted in the slides.
3. If only the network fails: the models and encoders are cached locally, so `python predict_multimodal.py ...` still works offline.
