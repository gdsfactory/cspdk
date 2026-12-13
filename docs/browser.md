---
hide:
  - toc
---

# Layout browser

<link rel="stylesheet" href="browser.css">
<div id="catalogue">
  <div class="filters">
    <select aria-label="Platform"><option value="">All platforms</option></select>
    <input type="search" aria-label="Search layouts and models" placeholder="Search by name or platform">
  </div>
  <div class="groups" role="group" aria-label="Category"></div>
  <p role="status">Loading previews…</p>
  <noscript>Enable JavaScript to explore the layouts, or open a cell or model page under Reference.</noscript>
  <div class="tiles"></div>
  <dialog aria-labelledby="layout-title">
    <div class="heading">
      <strong id="layout-title"></strong>
      <button type="button" aria-label="Close preview">Close ×</button>
    </div>
    <div class="stage"></div>
    <div class="actions"></div>
  </dialog>
</div>
<script type="module" src="browser.js"></script>
