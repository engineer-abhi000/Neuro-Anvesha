import { Navigate, Route, Routes } from 'react-router-dom';
import AppLayout from './layouts/AppLayout.jsx';
import Dashboard from './pages/Dashboard/Dashboard.jsx';
import MRIAnalysis from './pages/MRIAnalysis/MRIAnalysis.jsx';
import ClassificationResults from './pages/ClassificationResults/ClassificationResults.jsx';
import ModelPerformance from './pages/ModelPerformance/ModelPerformance.jsx';
import Experiments from './pages/Experiments/Experiments.jsx';

export default function App() {
  return <Routes><Route element={<AppLayout />}>
    <Route index element={<Dashboard />} />
    <Route path="mri-analysis" element={<MRIAnalysis />} />
    <Route path="classification-results" element={<ClassificationResults />} />
    <Route path="model-performance" element={<ModelPerformance />} />
    <Route path="experiments" element={<Experiments />} />
    <Route path="*" element={<Navigate to="/" replace />} />
  </Route></Routes>;
}
