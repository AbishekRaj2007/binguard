# Binguard live demo (Raspberry Pi 5)

This guide is for the teammate standing at the Pi's HDMI monitor. The project is already installed at `/home/sanjay/binguard`. Use the **Pi's Terminal** for the commands below. Keep that terminal open while showing the web app.

## Start after a reboot

1. Turn on the Pi, log in as `sanjay`, and make sure the USB webcam is connected.
2. Open **Terminal** on the Pi desktop and run:

   ```bash
   cd /home/sanjay/binguard
   .venv/bin/python scripts/web_app.py --mode accurate --taxonomy wet_dry --port 8000
   ```

3. Wait for `Dry-Bin Guard is running` in Terminal. Open **Chromium** on the Pi and go to **http://localhost:8000**.
4. In the page, select **Live camera → Start camera**. Allow camera access if Chromium asks. Hold **one item** close enough to fill much of the frame, then press **Capture** (or the space bar).
5. Show the predicted category, the model's confidence/review indicator, and the **Annotated image** button. Mark a result ✓ or ✗ in the session history so the live accuracy reflects what you actually showed.

If you show an item that is absent from the known descriptions, choose **Item missing? Report it**
on its session card. Type the object name and choose its correct bin. The Pi saves the photo and
marks the description as **pending review**. This does not instantly retrain MobileCLIP or
change the taxonomy. A teammate can review it later with:

```bash
cd /home/sanjay/binguard
.venv/bin/python scripts/review_new_items.py list wet_dry
```

After checking the photo, the reviewer can approve a proposal by its displayed photo key:

```bash
.venv/bin/python scripts/review_new_items.py approve wet_dry PHOTO_KEY --phrase "a candy wrapper"
```

Approval adds a CLIP **text vector** for that description to the local `.npz` file. If the
phrase is not in the offline concept bank, approval needs the Mac with `open_clip` installed;
the report stays pending on the Pi. Restart the server after approval. See the README's
“Report an item missing” section for the Mac transfer and deployment steps.

The Pi runs inference locally; the page at `localhost` does not need internet. `accurate` is **MobileCLIP2-S0 FP32**. `wet_dry` gives the **Wet / Dry** categories.

The **Runtime** menu switches between ExecuTorch Python and C++. C++ is disabled until
`bash cpp/build.sh` has been run on the Pi. Switching works without restarting the page;
for the lowest RAM, restart the server after building with `--engine cpp` so Python's
already loaded libraries do not remain in memory.

## Suggested short presentation

1. Show a food scrap, then a clean bottle or can. Say: “The same offline model routes each photo using our Wet/Dry category rules.”
2. Capture each item and show the result. Click **Annotated image** to show or download a labelled photo.
3. Explain: “The app flags uncertain results for a person to review. We measured the model on labelled images; this live session also lets us mark correct and incorrect answers.”
   If useful, report a missing object to show the human-review loop. Say that a high category score
   does not prove the object was in the known description list.
4. If an image contains several objects or a small object against a busy background, move one item closer and capture again. The app classifies the whole photo; it does not locate every item in a pile.

**Do not call the displayed confidence an accuracy percentage.** It is a relative model score. Do not claim that a particular material is accepted for recycling without local collection guidance.

## Other prepared categories

To show **Recyclable / Non-Recyclable** instead, stop the server with **Ctrl+C** in Terminal and run:

```bash
cd /home/sanjay/binguard
.venv/bin/python scripts/web_app.py --mode accurate --taxonomy recyclable --port 8000
```

For **Biodegradable / Non-Biodegradable**, replace `recyclable` with `biodegradable`. These are separate category views, not four bins shown at once. Use Wet/Dry as the default judge demo. The experimental four-stream safety taxonomy has not been validated on all four categories and is not part of this demo.

## If something goes wrong

| What you see | What to do |
| --- | --- |
| Page does not open | Check that Terminal says the server is running; reload `http://localhost:8000`. |
| `Address already in use` | The app is probably already running. Open `http://localhost:8000`; use its existing Terminal window to stop it with Ctrl+C if you need to restart. |
| Camera does not appear | Check the USB connection, allow camera permission in Chromium, then reload and choose the webcam in the camera menu. Or select the **Image** tab and choose a sample photo. |
| Model or dependency error | Check that you are in `/home/sanjay/binguard` and use `.venv/bin/python`, not system `python3`. Save the exact error for debugging. |

To stop the demo cleanly, return to the Terminal running the server and press **Ctrl+C**.

## Optional terminal-only sample run

If the browser or webcam is unavailable, the real model can still run on the included sample photos:

```bash
cd /home/sanjay/binguard
.venv/bin/python tasks.py demo
```

Open `outputs/demo/results.md` to show the predictions and measured timings. Annotated images are in `outputs/demo/annotated/`.
