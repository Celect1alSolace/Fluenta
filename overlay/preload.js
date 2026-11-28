const { contextBridge, ipcRenderer } = require('electron')

contextBridge.exposeInMainWorld('clearStageOverlay', {
  cycleDisplay: () => ipcRenderer.send('clearstage:cycle-display'),
})
