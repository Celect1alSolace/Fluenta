import { createRoot } from 'react-dom/client'
import { App } from './App'
import { Stage } from './Stage'
import './styles.css'

const isStage = window.location.pathname.replace(/\/$/, '') === '/stage'
document.title = isStage ? 'ClearStage · Stage' : 'ClearStage · Presenter'
createRoot(document.getElementById('root')!).render(isStage ? <Stage /> : <App />)
