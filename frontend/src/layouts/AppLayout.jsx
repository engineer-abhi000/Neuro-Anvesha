import { NavLink, Outlet, useLocation } from 'react-router-dom';

const navigation = [
  { to: '/', label: 'Dashboard', icon: '▦', end: true },
  { to: '/mri-analysis', label: 'MRI Analysis', icon: '▣' },
  { to: '/classification-results', label: 'Classification Results', icon: '⌁' },
  { to: '/model-performance', label: 'Model Performance', icon: '◉' },
  { to: '/experiments', label: 'Experiments', icon: '◇' },
];
const titles = Object.fromEntries(navigation.map(({ to, label }) => [to, label]));

export default function AppLayout() {
  const { pathname } = useLocation();
  return <div className="app-shell">
    <aside className="sidebar">
      <NavLink className="brand" to="/" aria-label="NeuroAnvesha home"><span className="brand-mark">N</span><span>Neuro<span className="brand-light">Anvesha</span></span></NavLink>
      <div className="nav-caption">WORKSPACE</div>
      <nav className="nav-list" aria-label="Main navigation">{navigation.map((item) => <NavLink key={item.to} to={item.to} end={item.end} className={({ isActive }) => `nav-link${isActive ? ' active' : ''}`}><span className="nav-icon" aria-hidden="true">{item.icon}</span>{item.label}</NavLink>)}</nav>
      <div className="sidebar-foot"><span className="status-dot" />Research workspace<span>AI-assisted decision support</span></div>
    </aside>
    <main className="main-content">
      <header className="topbar"><div className="breadcrumb">Workspace <span>/</span> <strong>{titles[pathname] || 'Workspace'}</strong></div><div className="user-chip"><span className="user-avatar">R</span><span>Researcher</span><span className="chevron">⌄</span></div></header>
      <Outlet />
      <footer className="app-footer">NeuroAnvesha <span>Research prototype · For research and decision support</span></footer>
    </main>
  </div>;
}
