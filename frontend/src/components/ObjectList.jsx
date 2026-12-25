export default function ObjectList() {
  return (
    <section id="list" aria-label="Objects">
      <h2>Objects</h2>
      <p id="tally" className="note"></p>
      <div id="key" className="key" hidden></div>
      <button className="btn" id="colors" aria-pressed="true" hidden>Colour objects by result</button>
      <table id="objTable"></table>
      <div id="detail"></div>
    </section>
  )
}
