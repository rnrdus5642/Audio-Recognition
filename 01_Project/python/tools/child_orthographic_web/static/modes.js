'use strict';

window.TestModes = (() => {
  const tabs = [...document.querySelectorAll('.mode-tab')];
  const panels = [...document.querySelectorAll('.mode-panel')];

  function syncControls() {
    const active = !!window.WordGame?.active || !!window.SentenceGame?.active || !!window.SharedAnswers?.busy;
    tabs.forEach(tab => { tab.disabled = active; });
    $('mode-switch-note').hidden = !active;
  }

  function select(tab, focus = false) {
    if (!tab || window.WordGame?.active || window.SentenceGame?.active) return;
    const panelId = tab.getAttribute('aria-controls');
    if (panelId !== 'mode-panel-multi') {
      $(panelId).append($('word-workspace'));
      window.WordGame.setMode(panelId === 'mode-panel-double' ? 'double' : 'single');
    }
    tabs.forEach(item => {
      const selected = item === tab;
      item.setAttribute('aria-selected', String(selected));
      item.tabIndex = selected ? 0 : -1;
    });
    panels.forEach(panel => { panel.hidden = panel.id !== panelId; });
    $('playback').pause(); $('sentence-playback').pause();
    if (panelId === 'mode-panel-multi') window.SentenceGame?.activate();
    history.replaceState(null, '', `#${panelId.replace('mode-panel-', '')}`);
    if (focus) tab.focus();
  }

  tabs.forEach((tab, index) => {
    tab.addEventListener('click', () => select(tab));
    tab.addEventListener('keydown', event => {
      let next;
      if (event.key === 'ArrowRight') next = (index + 1) % tabs.length;
      else if (event.key === 'ArrowLeft') next = (index + tabs.length - 1) % tabs.length;
      else if (event.key === 'Home') next = 0;
      else if (event.key === 'End') next = tabs.length - 1;
      else return;
      event.preventDefault();
      select(tabs[next], true);
    });
  });

  document.querySelectorAll('[data-mode-target]').forEach(button => {
    button.addEventListener('click', () => select($(button.dataset.modeTarget), true));
  });

  syncControls();
  const initial = location.hash.slice(1);
  if (['single', 'double', 'multi'].includes(initial)) select($(`mode-tab-${initial}`));
  return { syncControls };
})();
