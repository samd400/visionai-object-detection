/**
 * VisionAI – Global dashboard JS
 * Handles nav status indicator (shared across all pages)
 */

// Poll status every 2s just to keep nav indicator updated on non-index pages
(function () {
  async function updateNavStatus() {
    try {
      const r = await fetch('/api/status');
      if (!r.ok) throw new Error();
      const d = await r.json();
      setGlobalStatus(d.active);
    } catch {
      setGlobalStatus(false);
    }
  }

  setInterval(updateNavStatus, 2000);
  updateNavStatus();
})();

/**
 * Update the global nav status dot + label.
 * @param {boolean} active
 */
function setGlobalStatus(active) {
  const dot   = document.getElementById('globalStatusDot');
  const label = document.getElementById('globalStatusLabel');
  if (!dot || !label) return;
  if (active) {
    dot.classList.add('active');
    label.textContent = 'Detecting';
    label.style.color = 'var(--accent)';
  } else {
    dot.classList.remove('active');
    label.textContent = 'Offline';
    label.style.color = 'var(--muted)';
  }
}
