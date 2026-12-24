import GravityTab from './GravityTab.jsx'
import RobotTab from './RobotTab.jsx'
import RoomTab from './RoomTab.jsx'

export default function Tools() {
  return (
    <section id="tools" aria-label="Tools">
      <div id="job" className="check" role="status" hidden>
        <b id="jobTitle"></b>
        <ol id="jobSteps"></ol>
        <p id="jobText" className="note"></p>
        <a id="jobLink" target="_blank" rel="noopener">See this run on Kaggle</a>
      </div>
      {/* The tabs are hidden unless the address has ?tests */}
      <div role="tablist" aria-label="Tools">
        <button role="tab" id="t-room" aria-controls="p-room" aria-selected="true">Room</button>
        <button role="tab" id="t-grav" aria-controls="p-grav" aria-selected="false" tabIndex={-1}>Gravity</button>
        <button role="tab" id="t-robot" aria-controls="p-robot" aria-selected="false" tabIndex={-1}>Robot test</button>
      </div>
      <RoomTab />
      <GravityTab />
      <RobotTab />
    </section>
  )
}
