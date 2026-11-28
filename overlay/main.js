const path = require('node:path')
const { app, BrowserWindow, globalShortcut, ipcMain, Menu, nativeImage, screen, Tray } = require('electron')

const STAGE_URL = 'http://localhost:5173/stage'
const DISPLAY_SHORTCUT = 'Command+Alt+Shift+H'
const VISIBILITY_SHORTCUT = 'Command+Alt+Shift+X'
const MIN_WIDTH = 280
const MIN_HEIGHT = 160
const SIZES = { S: [320, 240], M: [420, 520], L: [650, 640] }
let hud
let tray
let resizeStart
let visible = true

function placeOn(display, width, height) {
  const area = display.workArea
  const w = Math.min(width, area.width - 24)
  const h = Math.min(height, area.height - 24)
  hud.setBounds({ x: area.x + area.width - w - 12, y: area.y + 12, width: w, height: h })
}

function cycleDisplay() {
  const displays = screen.getAllDisplays().sort((a, b) => a.bounds.x - b.bounds.x || a.bounds.y - b.bounds.y)
  if (displays.length < 2) return
  resizeStart = undefined
  const bounds = hud.getBounds()
  const current = screen.getDisplayMatching(bounds)
  const index = displays.findIndex(display => display.id === current.id)
  placeOn(displays[(index + 1) % displays.length], bounds.width, bounds.height)
}

function setSize(preset) {
  if (!Object.hasOwn(SIZES, preset)) return
  resizeStart = undefined
  placeOn(screen.getDisplayMatching(hud.getBounds()), ...SIZES[preset])
}

function resize(phase) {
  if (phase === 'end') {
    resizeStart = undefined
    return
  }

  const cursor = screen.getCursorScreenPoint()
  if (phase === 'start') {
    const bounds = hud.getBounds()
    resizeStart = { cursor, bounds, area: screen.getDisplayMatching(bounds).workArea }
  } else if (phase === 'move' && resizeStart) {
    const { cursor: initial, bounds, area } = resizeStart
    const width = Math.max(MIN_WIDTH, Math.min(bounds.width + cursor.x - initial.x, area.x + area.width - bounds.x))
    const height = Math.max(MIN_HEIGHT, Math.min(bounds.height + cursor.y - initial.y, area.y + area.height - bounds.y))
    hud.setBounds({ ...bounds, width, height })
  }
}

function setVisible(value, notify = false) {
  visible = value
  if (visible) {
    if (!hud.isVisible()) hud.showInactive()
  } else {
    resizeStart = undefined
    hud.hide()
  }
  refreshTray()
  if (notify) hud.webContents.send('clearstage:visibility-changed', visible)
}

function refreshTray() {
  tray?.setContextMenu(Menu.buildFromTemplate([
    { label: visible ? 'Hide HUD' : 'Show HUD', click: () => setVisible(!visible, true) },
    ...Object.keys(SIZES).map(size => ({ label: 'Size ' + size, click: () => setSize(size) })),
    { label: 'Move Display', click: cycleDisplay },
    { type: 'separator' },
    { label: 'Quit', click: () => app.quit() },
  ]))
}

function createTray() {
  const pixels = Buffer.alloc(32 * 32 * 4)
  for (const [x, height] of [[6, 12], [14, 24], [22, 17]]) {
    for (let y = Math.floor((32 - height) / 2); y < Math.floor((32 + height) / 2); y += 1) {
      for (let column = x; column < x + 4; column += 1) pixels[(y * 32 + column) * 4 + 3] = 255
    }
  }
  const icon = nativeImage.createFromBitmap(pixels, { width: 32, height: 32, scaleFactor: 2 })
  icon.setTemplateImage(true)
  tray = new Tray(icon)
  tray.setToolTip('ClearStage HUD')
  refreshTray()
}

app.setName('ClearStage Overlay')
app.whenReady().then(async () => {
  app.setActivationPolicy('accessory')
  hud = new BrowserWindow({
    type: 'panel', frame: false, hasShadow: true, resizable: true, roundedCorners: true,
    width: SIZES.M[0], height: SIZES.M[1], minWidth: MIN_WIDTH, minHeight: MIN_HEIGHT,
    focusable: false, acceptFirstMouse: true, fullscreenable: false, show: false,
    title: 'ClearStage Overlay', vibrancy: 'under-window', visualEffectState: 'active',
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'), contextIsolation: true, sandbox: true, backgroundThrottling: false,
    },
  })
  const active = screen.getDisplayNearestPoint(screen.getCursorScreenPoint())
  placeOn(!active.internal ? active : screen.getAllDisplays().find(display => !display.internal) ?? active, ...SIZES.M)
  hud.setAlwaysOnTop(true, 'screen-saver')
  hud.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true })
  hud.webContents.on('will-navigate', event => event.preventDefault())
  hud.webContents.setWindowOpenHandler(() => ({ action: 'deny' }))
  hud.webContents.on('page-title-updated', event => event.preventDefault())
  ipcMain.on('clearstage:hud-control', (event, action, value) => {
    if (event.sender !== hud.webContents || event.senderFrame?.url !== STAGE_URL) return
    if (action === 'display') cycleDisplay()
    if (action === 'size') setSize(value)
    if (action === 'resize') resize(value)
    if (action === 'visibility' && typeof value === 'boolean') setVisible(value)
    if (action === 'hide') setVisible(false, true)
  })
  if (!globalShortcut.register(DISPLAY_SHORTCUT, cycleDisplay)) console.warn('ClearStage could not register Cmd+Option+Shift+H.')
  if (!globalShortcut.register(VISIBILITY_SHORTCUT, () => setVisible(!visible, true))) {
    console.warn('ClearStage could not register Cmd+Option+Shift+X. Use the menu-bar icon.')
  }
  createTray()
  await hud.loadURL(STAGE_URL)
  setVisible(visible)
}).catch(error => {
  console.error('ClearStage overlay could not start:', error.message)
  globalShortcut.unregisterAll()
  app.exit(1)
})

app.on('window-all-closed', () => app.quit())
app.on('will-quit', () => {
  globalShortcut.unregisterAll()
  tray?.destroy()
})
process.on('SIGTERM', () => app.quit())
process.on('SIGINT', () => app.quit())
