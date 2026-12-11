(() => {
  "use strict";
  const paths = {
    chat:'<path d="M4 4h16a1 1 0 0 1 1 1v11a1 1 0 0 1-1 1H9l-5 4v-4H3V5a1 1 0 0 1 1-1z"/><path d="M7 9h10m-10 4h6"/>',
    wave:'<path d="M2 13h4l3-8 4 15 3-12 2 5h4"/>',
    dashboard:'<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
    pulse:'<path d="M2 12h5l3-8 4 16 3-8h5"/>',
    queue:'<rect x="3" y="4" width="18" height="6" rx="2"/><rect x="3" y="14" width="18" height="6" rx="2"/><path d="M6 7h.1M6 17h.1"/>',
    book:'<path d="M12 6c-3-2-6-2-9-1v14c3-1 6-1 9 1 3-2 6-2 9-1V5c-3-1-6-1-9 1v14"/>',
    help:'<circle cx="12" cy="12" r="9"/><path d="M9.2 9a2.8 2.8 0 0 1 5.6.4c0 2.1-2.8 2.3-2.8 4.6m0 3h.01"/>',
    terminal:'<path d="m5 7 5 5-5 5m8 0h6"/>',
    panel:'<rect x="3" y="4" width="18" height="16" rx="2.5"/><path d="M9 4v16"/>',
    box:'<path d="m12 2 9 5v10l-9 5-9-5V7zM3 7l9 5 9-5m-9 5v10"/>',
    layers:'<path d="m12 3 10 5-10 5L2 8zm-10 9 10 5 10-5M2 16l10 5 10-5"/>',
    target:'<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="4"/><circle cx="12" cy="12" r=".7" fill="currentColor"/>',
    sliders:'<path d="M4 7h7m4 0h5M4 17h3m4 0h9"/><circle cx="13" cy="7" r="2"/><circle cx="9" cy="17" r="2"/>',
    chart:'<path d="M3 3v17h18M6 14l4-5 4 4 6-8"/>',
    file:'<path d="M6 3h8l4 4v14H6zM14 3v5h4"/>',
    folder:'<path d="M3 7V5h7l2 2h9v13H3z"/>',
    caret:'<path d="m8 10 4 4 4-4"/>',
    arrow:'<path d="M5 12h14m-5-5 5 5-5 5"/>',
    external:'<path d="M14 3h7v7m0-7L10 14m0-10H4v16h16v-6"/>',
    plus:'<path d="M12 5v14M5 12h14"/>',
    check:'<path d="m5 12 4 4L19 6"/>',
    caution:'<path d="M12 7v6m0 3.5h.01"/><circle cx="12" cy="12" r="9"/>',
    refresh:'<path d="M20 6v5h-5m5-.5a8 8 0 1 0-.7 6M20 6l-2 2"/>',
    search:'<circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 5 5"/>',
    x:'<path d="m6 6 12 12M18 6 6 18"/>',
    chip:'<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4m6-4v4M9 18v4m6-4v4M2 9h4m-4 6h4m12-6h4m-4 6h4"/>',
    clock:'<circle cx="12" cy="12" r="9"/><path d="M12 6v6l4 2"/>',
    link:'<path d="m9 15 6-6m-7 4-2 2a3 3 0 1 0 4 4l3-3m-2-8 3-3a3 3 0 1 1 4 4l-2 2"/>',
    list:'<path d="M8 6h13M8 12h13M8 18h13M3 6h.1m0 6h.1m0 6h.1"/>',
    download:'<path d="M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4"/>',
    play:'<path d="m7 4 13 8-13 8z"/>',
    flag:'<path d="M5 21V4c4-3 9 3 14 0v10c-5 3-10-3-14 0"/>'
  };
  window.rfIcon = name => '<svg aria-hidden="true" focusable="false" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">' + (paths[name] || '') + '</svg>';
  document.querySelectorAll('[data-icon]').forEach(el => { el.innerHTML = window.rfIcon(el.dataset.icon); });
})();
