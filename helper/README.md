# Helper: photo to 3D room

`Start simulator.bat` starts `room_helper.py`. It does the work for the **Add a photo** button on http://127.0.0.1:8765,
starts the page in [`frontend/`](../frontend/README.md) next to it, and opens that at http://localhost:5173. Only this PC can
reach them, and the helper refuses requests from other websites.

The page needs [Node.js](https://nodejs.org/) 20.19+ or 22.12+. The first start installs its packages.

It uses your own GPU when `local-gpu/` is set up (see [`local-gpu/README.md`](../local-gpu/README.md)), and Kaggle when it
is not. To use Kaggle anyway, start it with `"Start simulator.bat" --kaggle`.

## What it does on your own GPU

- Runs `local-gpu/make_room.py`, with SAM 3 if it is set up and Mask2Former if not. The photo never leaves the PC.
- Runs `local-gpu/sam3d/` in WSL to give up to 12 objects, biggest first, their real shapes. If that is not set up or
  fails, you still get the room with simple shapes, and the page says why.
- Puts one zip in `inputs/rooms/`, which git ignores, and removes its working files from `local-gpu/runs/`. After a
  problem it keeps them, with the messages in `log.txt` in the folder ending in `_shapes`.
- Tick **Close-up of a desk top** for a photo with no floor in it.

Closing the browser tab is fine. Closing the black window stops the room, so add the photo again. The helper keeps
Windows from going to sleep while it works, but closing the lid can still stop it.

## What it does on Kaggle

- Uploads the photo to a **private** dataset, `room-twin-photo`. Each new photo replaces the last one.
- Runs `room-reconstruction/room_twin_kaggle.ipynb` as a **private** notebook, `room-twin-from-photo`, on a T4 GPU, for 2 hours at most.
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

`python helper/tests/test_room_helper.py` uses stand-ins for Kaggle and for the GPU scripts and needs no account or packages.
