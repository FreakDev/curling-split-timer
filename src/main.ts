import './styles.css';
import { startTimerApp } from './app';

// Page principale : chronométrage en direct à la caméra du téléphone (aucune mesure de debug)
startTimerApp({ autoStartCamera: true });
