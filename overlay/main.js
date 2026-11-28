const path = require('node:path')
const { app, BrowserWindow, globalShortcut, ipcMain, screen } = require('electron')

const STAGE_URL = 'http://localhost:5173/stage'
const DISPLAY_SHORTCUT = 'Command+Alt+Shift+H'
let hud

function placeOn(display, width = 420, height = 520) {
  const area = display.workArea
  const w = Math.min(width, area.width - 24)
  const h = Math.min(height, area.height - 24)
  hud.setBounds({ x: area.x + area.width - w - 12, y: area.y + 12, width: w, height: h })
}

function cycleDisplay() {
  const displays = screen.getAllDisplays().sort((a, b) => a.bounds.x - b.bounds.x || a.bounds.y - b.bounds.y)
  if (!hud || hud.isDestroyed() || displays.length < 2) return
  const bounds = hud.getBounds()
  const current = screen.getDisplayMatching(bounds)
  const index = displays.findIndex(display => display.id === current.id)
  placeOn(displays[(index + 1) % displays.length], bounds.width, bounds.height)
}

app.setName('ClearStage Overlay')
app.whenReady().then(async () => {
  app.setActivationPolicy('accessory')
  hud = new BrowserWindow({
    type: 'panel', transparent: true, frame: false, hasShadow: true, resizable: true,
    width: 420, height: 520, minWidth: 320, minHeight: 200,
    focusable: false, acceptFirstMouse: true, fullscreenable: false, show: false,
    title: 'ClearStage Overlay', vibrancy: 'under-window', visualEffectState: 'active',
    webPreferences: { preload: path.join(__dirname, 'preload.js'), contextIsolation: true, sandbox: true },
  })
  const active = screen.getDisplayNearestPoint(screen.getCursorScreenPoint())
  placeOn(!active.internal ? active : screen.getAllDisplays().find(display => !display.internal) ?? active)
  hud.setAlwaysOnTop(true, 'screen-saver')
  hud.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true })
  hud.webContents.on('will-navigate', event => event.preventDefault())
  hud.webContents.setWindowOpenHandler(() => ({ action: 'deny' }))
  hud.webContents.on('page-title-updated', event => event.preventDefault())
  ipcMain.on('clearstage:cycle-display', event => {
    if (event.sender === hud.webContents && event.senderFrame?.url === STAGE_URL) cycleDisplay()
  })
  if (!globalShortcut.register(DISPLAY_SHORTCUT, cycleDisplay)) {
    console.warn('ClearStage could not register Cmd+Option+Shift+H. Use the Display button.')
  }
  await hud.loadURL(STAGE_URL)
  hud.showInactive()
}).catch(error => {
  console.error('ClearStage overlay could not start:', error.message)
  globalShortcut.unregisterAll()
  app.exit(1)
})

app.on('window-all-closed', () => app.quit())
app.on('will-quit', () => globalShortcut.unregisterAll())
process.on('SIGTERM', () => app.quit())
process.on('SIGINT', () => app.quit())
