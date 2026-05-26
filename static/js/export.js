// Export results as CSV or JSON
function exportResults(format) {
  const rows = document.querySelectorAll('.result-item');
  const data = [];
  rows.forEach(row => {
    const docEl = row.querySelector('.doc-title');
    const scoreEl = row.querySelector('.doc-score');
    if (docEl && scoreEl) {
      data.push({
        document: docEl.textContent.trim(),
        score: parseFloat(scoreEl.textContent.trim())
      });
    }
  });

  if (data.length === 0) return;

  let blob, filename;
  if (format === 'json') {
    blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
    filename = 'search_results.json';
  } else {
    const header = 'Document,Score\n';
    const rows = data.map(d => `"${d.document}",${d.score}`).join('\n');
    blob = new Blob([header + rows], { type: 'text/csv' });
    filename = 'search_results.csv';
  }

  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
