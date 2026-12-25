export default function Header() {
  return (
    <header>
      <h1>Room Twin Simulator</h1>
      <select id="sceneSel" aria-label="Room"></select>
      <button className="btn main" id="add">Add a photo</button>
      <button className="btn" id="open">Open a room file</button>
    </header>
  )
}
