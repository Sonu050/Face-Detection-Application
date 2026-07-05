const form = document.getElementById('analysis-form');
const dropzone = document.getElementById('dropzone');
const input = document.getElementById('image-input');
const thresholdRange = document.getElementById('threshold');
const thresholdValue = document.getElementById('threshold-value');
const status = document.getElementById('status');
const results = document.getElementById('results');

thresholdRange.addEventListener('input', () => {
  thresholdValue.textContent = Number(thresholdRange.value).toFixed(2);
});

['dragenter', 'dragover'].forEach((eventName) => {
  dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropzone.classList.add('drag-over');
  });
});

['dragleave', 'dragend', 'drop'].forEach((eventName) => {
  dropzone.addEventListener(eventName, () => {
    dropzone.classList.remove('drag-over');
  });
});

dropzone.addEventListener('drop', (event) => {
  event.preventDefault();
  input.files = event.dataTransfer.files;
});

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const files = Array.from(input.files || []);

  if (files.length === 0) {
    status.textContent = 'Please select at least one image.';
    return;
  }

  const formData = new FormData();
  files.forEach((file) => formData.append('images', file));
  formData.append('threshold', thresholdRange.value);

  status.textContent = 'Analyzing portraits...';
  results.innerHTML = '<div class="results-empty">Processing your upload...</div>';

  try {
    const response = await fetch('/api/analyze', {
      method: 'POST',
      body: formData,
    });

    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.error || 'Analysis failed.');
    }

    renderResults(payload);
    status.textContent = `Processed ${payload.total_images} image(s) across ${payload.clusters.length} cluster(s).`;
  } catch (error) {
    status.textContent = error.message;
    results.innerHTML = '<div class="results-empty">No results available yet.</div>';
  }
});

function renderResults(payload) {
  if (!payload.clusters || payload.clusters.length === 0) {
    results.innerHTML = '<div class="results-empty">No confident identity clusters were found.</div>';
    return;
  }

  const markup = payload.clusters
    .map((cluster) => {
      const members = cluster.members
        .map((member) => `<div class="result-item"><strong>${escapeHtml(member.image_path.split('/').pop())}</strong><div class="confidence">Confidence ${member.confidence}%</div></div>`)
        .join('');

      return `
        <article class="cluster-card">
          <div class="cluster-header">
            <strong>${escapeHtml(cluster.cluster_id)}</strong>
            <span>${cluster.member_count} image(s)</span>
          </div>
          <div class="cluster-list">${members}</div>
        </article>
      `;
    })
    .join('');

  results.innerHTML = markup;
}

function escapeHtml(text) {
  return text
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}
