export default function GravityTab() {
  return (
    <div role="tabpanel" id="p-grav" aria-labelledby="t-grav" hidden>
      <h2>Gravity</h2>
      <label className="row" htmlFor="g">Strength <output id="gVal"></output></label>
      <input id="g" type="range" min="0" max="25" step="0.01" defaultValue="9.81" />
      <div className="btns">
        <button className="btn" data-g="1.62">Moon</button>
        <button className="btn" data-g="3.71">Mars</button>
        <button className="btn" data-g="9.81">Earth</button>
        <button className="btn" data-g="24.79">Jupiter</button>
      </div>
      <label className="row" htmlFor="tilt">Tilt the room <output id="tiltVal"></output></label>
      <input id="tilt" type="range" min="-45" max="45" step="1" defaultValue="0" />
      <p className="note">The view stays level; objects slide as if the floor sloped left or right.</p>
      <h2>Earthquake</h2>
      <label className="row" htmlFor="sh">Shake size <output id="shVal"></output></label>
      <input id="sh" type="range" min="0.2" max="6" step="0.2" defaultValue="2" />
      <div className="btns">
        <button className="btn main" id="shake">Shake for 3 seconds</button>
        <button className="btn" id="quake" aria-pressed="false">Keep shaking</button>
      </div>
      <h2>What happened</h2>
      <p className="note" id="logEmpty">Nothing yet. Shake the room, tilt it, or click an object to push it.</p>
      <ul id="log"></ul>
    </div>
  )
}
