export default function OpenRoomDialog() {
  return (
    <dialog id="dlg" aria-labelledby="dlgTitle">
      <h2 id="dlgTitle">Open a room file</h2>
      <p>Open a room you made earlier: the room's zip file. Don't unzip it.</p>
      <div className="target">
        <button className="btn main" id="choose">Choose files</button>
        <p className="note" style={{ margin: '10px 0 0' }}>The room zip, or room_scene.json. You can add the photo and .glb meshes at the same time. You can also drag them onto the page.</p>
      </div>
      <input type="file" id="file" multiple hidden accept=".json,.zip,.glb,.jpg,.jpeg,.png,.webp" />
      <div className="error" id="openError" role="alert" hidden></div>
      <p className="note">Files are read in your browser and are never uploaded.</p>
      <div className="btns"><button className="btn" id="closeDlg">Close</button></div>
    </dialog>
  )
}
