'use strict';

window.SharedAnswers = (() => {
  let saved = null, busy = true, blocked = false;
  const selectedIds = ['double-target-first', 'double-target-second'];
  const cleanWord = word => word.normalize('NFC').trim().replace(/[?？]+$/, '').trim();
  const words = () => [...new Set($('game-targets').value.split(/[,\n\r]+/).map(cleanWord).filter(Boolean))];
  const active = () => !!window.WordGame?.active || !!window.SentenceGame?.active;
  const draft = () => ({ revision: saved?.revision || 0, words: words(),
    reference: $('sentence-reference').value.normalize('NFC').replace(/\s+/g, ' ').trim(),
    double_targets: selectedIds.map(id => $(id).value).filter(Boolean) });
  const equal = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  function errorFor(value) {
    if (value.words.length > 20 || value.words.some(word => !/^[가-힣]{1,20}$/.test(word)))
      return '공통 단어는 최대 20개, 각각 띄어쓰기 없는 한글 1~20글자로 입력해 주세요.';
    if (new Set(value.double_targets).size !== value.double_targets.length)
      return '두단어 모드에서는 서로 다른 두 단어를 선택해 주세요.';
    if (value.double_targets.some(word => !value.words.includes(word))) return '공통 목록에서 정답을 선택해 주세요.';
    return '';
  }
  function status(text, error = false) {
    $('answers-status').textContent = text;
    $('answers-status').classList.toggle('error', error);
  }
  function selectedText() {
    const input = $('sentence-reference');
    return cleanWord(input.value.slice(input.selectionStart, input.selectionEnd));
  }
  function controls() {
    const locked = busy || active() || !saved;
    ['game-targets', 'sentence-reference', ...selectedIds].forEach(id => $(id).disabled = locked);
    $('answers-save').disabled = locked || blocked || !!errorFor(draft()) || equal(draft(), saved);
    $('answers-reload').disabled = busy || active();
    $('answers-add-selection').disabled = locked || !/^[가-힣]{1,20}$/.test(selectedText());
    $('answers-word-buttons').querySelectorAll('button').forEach(button => { button.disabled = locked; });
  }
  function refreshSelectors(preferred = selectedIds.map(id => $(id).value)) {
    const available = words().filter(word => /^[가-힣]{1,20}$/.test(word));
    // Keep surviving selections; fill only a removed or unassigned selection.
    const selected = preferred.map(word => available.includes(word) ? word : '');
    if (selected[0] && selected[0] === selected[1]) selected[1] = '';
    selected.forEach((word, i) => { if (!word) selected[i] = available.find(item => !selected.includes(item)) || ''; });
    selectedIds.forEach((id, i) => {
      const options = available.map(word => new Option(word, word));
      $(id).replaceChildren(new Option('공통 단어를 선택하세요', ''), ...options);
      $(id).value = selected[i];
    });
  }
  function preview() {
    const value = draft();
    $('game-target-count').textContent = String(value.words.length);
    $('sentence-current-reference').textContent = value.reference || '위에서 정답 문장을 등록해 주세요.';
    $('sentence-shared-words').textContent = `공통 단어: ${value.words.join(' · ') || '등록된 단어 없음'}`;
    const buttons = value.words.filter(word => /^[가-힣]{1,20}$/.test(word)).map(word => {
      const button = document.createElement('button'); button.type = 'button'; button.textContent = word;
      button.title = `정답 문장에 ${word} 넣기`;
      button.onclick = () => {
        if (busy || active()) return;
        const input = $('sentence-reference');
        const start = input.selectionStart, end = input.selectionEnd;
        const prefix = start > 0 && !/\s/.test(input.value[start - 1]) ? ' ' : '';
        const suffix = end < input.value.length && !/\s|[.,!?。！？]/.test(input.value[end]) ? ' ' : '';
        const insert = prefix + word + suffix;
        if (input.value.length - (end - start) + insert.length > 300) {
          status('정답 문장은 300글자까지 입력할 수 있습니다.', true); return;
        }
        input.setRangeText(insert, start, end, 'end'); input.focus();
        input.dispatchEvent(new Event('input', { bubbles: true }));
      };
      return button;
    });
    $('answers-word-buttons').replaceChildren(...buttons);
    window.dispatchEvent(new CustomEvent('answers:change', { detail: value }));
  }
  function changed(rebuild = false) {
    if (busy || active()) return;
    if (rebuild) refreshSelectors();
    preview();
    if (!blocked) {
      const error = errorFor(draft());
      status(error || (equal(draft(), saved) ? '저장된 공통 정답을 사용합니다.' : '변경됨 · 저장하거나 테스트를 시작하면 세 모드에 함께 적용됩니다.'), !!error);
    }
    syncControls();
  }
  function apply(value) {
    saved = value;
    $('game-targets').value = value.words.join(', ');
    $('sentence-reference').value = value.reference;
    refreshSelectors(value.double_targets);
    preview();
  }
  async function load() {
    if (active()) return;
    busy = true; syncControls(); status('공통 정답을 불러오는 중…');
    try {
      const response = await fetch('/api/answers');
      const answer = await response.json();
      if (!response.ok) throw Error(typeof answer.detail === 'string' ? answer.detail : '공통 정답을 불러오지 못했습니다.');
      apply(answer); blocked = false;
      $('answers-reload').hidden = true;
      status('공통 정답 준비 완료 · 한 번 등록해서 세 모드에서 사용합니다.');
    } catch (error) {
      blocked = true; status(error.message, true); $('answers-reload').hidden = false;
    } finally { busy = false; syncControls(); }
  }
  async function ensureSaved() {
    if (busy || blocked || active() || !saved) return null;
    const value = draft(), error = errorFor(value);
    if (error) { status(error, true); return null; }
    if (saved.revision > 0 && equal(value, saved)) return structuredClone(saved);
    busy = true; syncControls(); status('공통 정답 저장 중…');
    try {
      const response = await fetch('/api/answers', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(value) });
      const answer = await response.json();
      if (!response.ok) {
        blocked = response.status === 409;
        $('answers-reload').hidden = !blocked;
        throw Error(typeof answer.detail === 'string' ? answer.detail : '공통 정답을 저장하지 못했습니다. 입력을 확인해 주세요.');
      }
      apply(answer); status('저장 완료 · 세 모드가 같은 공통 정답을 사용합니다.');
      return structuredClone(answer);
    } catch (error) { status(error.message, true); return null; }
    finally { busy = false; syncControls(); }
  }
  $('game-targets').addEventListener('input', () => changed(true));
  $('sentence-reference').addEventListener('input', () => changed());
  ['select', 'keyup', 'mouseup'].forEach(event => $('sentence-reference').addEventListener(event, controls));
  selectedIds.forEach(id => $(id).addEventListener('change', () => changed()));
  $('answers-add-selection').onclick = () => {
    const word = selectedText();
    if (busy || active() || !/^[가-힣]{1,20}$/.test(word)) return;
    const current = words();
    if (current.includes(word)) { status('이미 공통 목록에 등록된 단어입니다.'); return; }
    if (current.length >= 20) { status('공통 단어는 최대 20개까지 등록할 수 있습니다.', true); return; }
    $('game-targets').value = [...current, word].join(', '); changed(true);
  };
  $('answers-save').onclick = () => void ensureSaved();
  $('answers-reload').onclick = () => void load();
  window.addEventListener('beforeunload', event => {
    if (saved && !equal(draft(), saved)) { event.preventDefault(); event.returnValue = ''; }
  });
  void load();
  return { get busy() { return busy; }, get words() { return words(); }, ensureSaved, syncControls: controls,
    canUse(mode) {
      if (busy || blocked || !saved) return false;
      const value = draft();
      return !errorFor(value) && (mode === 'multi' ? !!value.reference : mode === 'double' ? value.double_targets.length === 2 : value.words.length > 0);
    } };
})();
