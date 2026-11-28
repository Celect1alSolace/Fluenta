import { createRoot } from 'react-dom/client'
import { Presenter } from './Presenter'
import { Stage } from './Stage'
import './styles.css'

const isStage = window.location.pathname.replace(/\/$/, '') === '/stage'
document.title = isStage ? 'ClearStage · Stage' : 'ClearStage · Presenter'
createRoot(document.getElementById('root')!).render(isStage ? <Stage /> : <Presenter />)
