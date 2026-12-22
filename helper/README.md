# Helper: photo to 3D room through your Kaggle account

`Start simulator.bat` starts `room_helper.py`. It opens the simulator at http://127.0.0.1:8765 and does the Kaggle work
for the **Add a photo** button. Only this PC can reach it, and it refuses requests from other websites.

## What it does on Kaggle

- Uploads the photo to a **private** dataset, `room-twin-photo`. Each new photo replaces the last one.
- Runs `phase1/room_twin_kaggle.ipynb` as a **private** notebook, `room-twin-from-photo`, on a T4 GPU, for 2 hours at most.
- Downloads the result to `inputs/rooms/`. Git ignores that folder. Delete a zip there to remove a room.

Closing the browser tab is fine. If you close the black window or restart the PC, the run continues on Kaggle and the
helper picks it up at the next start.

## SAM 3 (better object finding)

A notebook started this way doesn't get your `HF_TOKEN` automatically, so the first room uses Mask2Former. To try SAM 3:

1. Open the `room-twin-from-photo` notebook on Kaggle and choose **Edit**.
2. **Add-ons → Secrets**: tick `HF_TOKEN`.
3. Add a photo in the simulator again.

Whether Kaggle keeps the tick for runs started by the helper is **not confirmed yet**. The simulator says so when a room
was made without SAM 3. Never paste the token into a notebook or a file here.

## Kaggle key problems

The helper uses the sign-in Kaggle's own tool keeps in the `.kaggle` folder of your user folder.

- **"Kaggle did not accept your key":** the key there is old. Rename `kaggle.json` and `access_token` in that folder if
  they exist, then start the simulator again and sign in.
- **"No GPU" or "no internet":** verify your phone number in the Kaggle settings, and check your weekly GPU hours.
- **Kaggle did not start the notebook:** another GPU notebook may be running. Stop it on Kaggle, or wait.

## Tests

`python helper/tests/test_room_helper.py` uses a stand-in for Kaggle and needs no account or packages.
