export default function AddPhotoDialog() {
  return (
    <dialog id="addDlg" aria-labelledby="addTitle">
      <h2 id="addTitle">Turn a photo into a 3D room</h2>
      <div id="addReady" hidden>
        <p id="addHow"></p>
        <div className="target">
          <img id="preview" alt="The photo you chose" hidden />
          <button className="btn main" id="choosePhoto">Choose a photo</button>
          <p className="note" style={{ margin: '10px 0 0' }}>JPG, PNG or WebP. You can also drag it onto the page.</p>
        </div>
        <p className="note">Best results: stand in a corner or doorway, hold the phone level at chest height, and get some floor and a wall in the picture. Use the original photo, because WhatsApp removes the lens data that gives the right size.</p>
        <label id="deskBox" className="note" hidden><input type="checkbox" id="desk" /> Close-up of a desk top, with no floor in the picture</label>
        <p className="note" id="hours"></p>
      </div>
      <div id="addOff" hidden>
        <p>The helper that turns photos into 3D is not running.</p>
        <ol>
          <li>Double-click <b>Start simulator.bat</b> in the project folder.</li>
          <li>Keep its black window open.</li>
          <li>Close this message and choose <b>Add a photo</b> again.</li>
        </ol>
      </div>
      <div className="error" id="addError" role="alert" hidden></div>
      <input type="file" id="photoFile" hidden accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp" />
      <div className="btns">
        <button className="btn main" id="make" hidden>Make the 3D room</button>
        <button className="btn" id="closeAdd">Close</button>
      </div>
    </dialog>
  )
}
