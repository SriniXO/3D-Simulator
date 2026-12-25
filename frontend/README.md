# Frontend (React + three.js)

The web simulator. It started as a copy of `docs/index.html`, which is now only the public website.

Needs Node.js 20.19+ or 22.12+.

**Double-click `Start simulator.bat`** in the project folder. It starts the helper and this page together and opens
http://localhost:5173. The first time it also installs the packages.

By hand:

```
npm install
npm run dev      # http://localhost:5173
npm run lint
npm run build    # output in dist/
npm run preview  # shows the built version
```

The photo button needs the helper. If `npm run dev` is already running, `Start simulator.bat` uses that page.
The Vite server passes `/api` on to the helper on 127.0.0.1:8765 (`vite.config.js`). Without the helper the page still opens room files.

Add `?tests` to the address for gravity, shaking and the robot push test.

## Where things are

| File | What |
|---|---|
| `src/components/` | The page: header, tool tabs, 3D view, object list, dialogs |
| `src/simulator/simulator.js` | 3D view, physics, robot test, opening files, photo button |
| `src/simulator/constants.js` | Materials, verdicts and test limits |
| `src/simulator/sampleRooms.js` | The two sample rooms |
| `src/index.css` | All styles |

`simulator.js` fills in the elements by their `id`, so keep the ids. The components hold no React state for the same reason.

three.js and Rapier are pinned, because another Rapier version can give other physics results.
