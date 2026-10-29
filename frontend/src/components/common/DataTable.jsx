export function StatusBadge({ status }) {
  return <span className={`status-pill status-${String(status || 'unknown').toLowerCase()}`}>{status || 'unknown'}</span>;
}

export function DataTable({ columns, rows, rowKey }) {
  return <div className="table-scroll"><table><thead><tr>{columns.map((column) => <th key={column.key}>{column.label}</th>)}</tr></thead><tbody>{rows.map((row, index) => <tr key={rowKey ? rowKey(row) : index}>{columns.map((column) => <td key={column.key}>{column.render ? column.render(row) : row[column.key] ?? '—'}</td>)}</tr>)}</tbody></table></div>;
}
