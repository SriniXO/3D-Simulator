import { useEffect } from 'react'
import AddPhotoDialog from './components/AddPhotoDialog.jsx'
import Header from './components/Header.jsx'
import ObjectList from './components/ObjectList.jsx'
import OpenRoomDialog from './components/OpenRoomDialog.jsx'
import Tools from './components/Tools.jsx'
import Viewport from './components/Viewport.jsx'

// These components draw the page once and hold no state: simulator.js fills in and changes the elements itself.
// Don't give them state without moving that part out of simulator.js, or the two will overwrite each other.
export default function App() {
  useEffect(() => {
    // A module runs only once, so StrictMode's second effect does not start a second simulator.
    import('./simulator/simulator.js').catch((err) => {
      console.error(err)
      const cover = document.getElementById('cover')
      if (cover.textContent.startsWith('Loading')) cover.textContent = 'The 3D and physics engines could not be started. Reload the page to try again.'
    })
  }, [])

  return (
    <>
      <Header />
      <Tools />
      <Viewport />
      <ObjectList />
      <AddPhotoDialog />
      <OpenRoomDialog />
      <div id="dropzone" hidden>Drop to open this room</div>
    </>
  )
}

// The simulator can't be swapped while it runs, so a code change reloads the page. Style changes still show at once.
if (import.meta.hot) {
  import.meta.hot.on('vite:beforeUpdate', ({ updates }) => {
    if (updates.some((u) => u.type === 'js-update')) location.reload()
  })
}
