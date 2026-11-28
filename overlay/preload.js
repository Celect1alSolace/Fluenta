const { contextBridge, ipcRenderer } = require('electron')

contextBridge.exposeInMainWorld('clearstageOverlay', {
  cycleDisplay: () => ipcRenderer.send('clearstage:hud-control', 'display'),
  setSize: size => ipcRenderer.send('clearstage:hud-control', 'size', size),
  resize: phase => ipcRenderer.send('clearstage:hud-control', 'resize', phase),
  applyVisibility: visible => ipcRenderer.send('clearstage:hud-control', 'visibility', visible),
  hide: () => ipcRenderer.send('clearstage:hud-control', 'hide'),
  onVisibilityChanged: callback => {
    const listener = (_event, visible) => callback(visible)
    ipcRenderer.on('clearstage:visibility-changed', listener)
    return () => ipcRenderer.removeListener('clearstage:visibility-changed', listener)
  },
})
