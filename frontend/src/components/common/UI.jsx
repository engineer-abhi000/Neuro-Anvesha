export function PageHeader({ eyebrow = 'NEUROANVESHA', title, description, action }) {
  return <div className="page-heading"><div><p className="eyebrow">{eyebrow}</p><h1>{title}</h1><p className="page-description">{description}</p></div>{action}</div>;
}

export function Notice({ children, tone = 'info' }) {
  return <div className={`alert alert-${tone}`} role={tone === 'error' ? 'alert' : 'status'}>{children}</div>;
}

export function LoadState({ label = 'Loading data…' }) {
  return <div className="table-loading" role="status"><span className="spinner" />{label}</div>;
}

export function EmptyState({ title, message, action }) {
  return <div className="empty-state"><span className="empty-icon" aria-hidden="true">⌕</span><h3>{title}</h3><p>{message}</p>{action}</div>;
}

export function Panel({ title, description, action, children, className = '' }) {
  return <section className={`panel ${className}`}><div className="panel-heading"><div><h2>{title}</h2>{description && <p>{description}</p>}</div>{action}</div>{children}</section>;
}
