export default function Viewport() {
  return (
    <main id="view">
      <img id="ghost" alt="" hidden />
      <p id="hint" role="status"></p>
      <div id="tag" hidden></div>
      <div id="play">
        <button className="btn" id="pause" aria-pressed="false">Pause</button>
        <button className="btn" id="slow" aria-pressed="false">Slow motion</button>
        <button className="btn" id="reset">Reset</button>
        <button className="btn" id="home">Whole room</button>
        <button className="btn" id="shot">Save picture</button>
      </div>
      <div id="cover" role="status">Loading the 3D and physics engines</div>
    </main>
  )
}
