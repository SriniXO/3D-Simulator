export default function RobotTab() {
  return (
    <div role="tabpanel" id="p-robot" aria-labelledby="t-robot" hidden>
      <h2>Which objects can a robot push?</h2>
      <p>A virtual fingertip pushes every object from each side, in its own copy of the room, and sorts it by the worst result.</p>
      <div className="btns">
        <button className="btn main" id="run">Test every object</button>
        <button className="btn" id="cancel" hidden>Stop</button>
      </div>
      <progress id="progress" max="1" value="0" hidden></progress>
      <p className="note" id="runInfo" role="status">Usually takes 2 to 30 seconds. The room on screen stays still while it runs.</p>
      <div className="check warn" id="stale" hidden>Settings changed since this test. Run it again to update the results.</div>
      <div id="exports" hidden>
        <h2>Save the results</h2>
        <div className="btns" style={{ marginTop: 4 }}>
          <button className="btn" id="saveReport">Report (.md)</button>
          <button className="btn" id="saveMap">All numbers (.json)</button>
        </div>
      </div>
      <details>
        <summary>Robot settings</summary>
        <label className="row" htmlFor="sp">Push speed <output id="spVal"></output></label>
        <input id="sp" type="range" min="0.05" max="1" step="0.05" defaultValue="0.25" />
        <label className="row" htmlFor="dp">Push distance after touching <output id="dpVal"></output></label>
        <input id="dp" type="range" min="2" max="30" step="1" defaultValue="10" />
        <label className="row" htmlFor="fl">Strongest push <output id="flVal"></output></label>
        <input id="fl" type="range" min="5" max="100" step="1" defaultValue="25" />
        <label className="row" htmlFor="ph">Touch height, share of object <output id="phVal"></output></label>
        <input id="ph" type="range" min="20" max="90" step="5" defaultValue="60" />
        <label className="stack">Sides to try{' '}
          <select id="nd" defaultValue="8">
            <option value="4">4 sides</option>
            <option value="8">8 sides</option>
          </select>
        </label>
        <label className="stack">Pushes per side{' '}
          <select id="rp" defaultValue="3">
            <option value="1">1</option>
            <option value="3">3 in a row</option>
            <option value="5">5 in a row</option>
          </select>
        </label>
      </details>
      <p className="note" style={{ marginTop: 14 }}>Weight and grip are guessed from the type of object, because a photo can't show them. Treat the results as estimates.</p>
    </div>
  )
}
