export default function RoomTab() {
  return (
    <div role="tabpanel" id="p-room" aria-labelledby="t-room">
      <h2 id="roomName"></h2>
      <dl className="facts" id="facts"></dl>
      <div className="btns" id="physBox" hidden style={{ marginTop: 0 }}>
        <button className="btn" id="phys" aria-pressed="false">Show physics shapes</button>
      </div>
      <div id="settle" className="check"></div>
      <div id="photoBox">
        <h2>Compare with the photo</h2>
        <img id="photo" alt="The photo this room was rebuilt from" />
        <div className="btns" style={{ marginTop: 0 }}>
          <button className="btn" id="match" aria-pressed="false">Stand where the photo was taken</button>
        </div>
        <div id="fadeBox" hidden>
          <label className="row" htmlFor="fade">Photo over the 3D room <output id="fadeVal"></output></label>
          <input id="fade" type="range" min="0" max="100" defaultValue="50" />
        </div>
      </div>
      <div id="roomNotes"></div>
      <details>
        <summary>Slow computer?</summary>
        <label className="stack"><input type="checkbox" id="low" /> Low-power drawing (no shadows, fewer pixels)</label>
        <p className="note">The page switches this on by itself if drawing is slow. The physics results stay the same.</p>
      </details>
    </div>
  )
}
