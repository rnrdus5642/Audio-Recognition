'use strict';

window.SentenceGame = (() => {
  let state = null, model = { ready: false }, pollTimer = null, activated = false, recovery = null;
  let historyGeneration = 0;
  const canvas = $('sentence-waveform'), drawing = canvas.getContext('2d');
  const decisionLabels = { correct: '정답입니다', retry: '다시 말해 주세요', uncertain: '판정 보류', no_speech: '말소리가 없습니다' };

  function note(text = '', error = false) {
    $('sentence-message').textContent = text;
    $('sentence-message').classList.toggle('error', error);
  }
  function controls() {
    const active = !!state?.active, capturing = !!state?.capturing;
    const configured = !!window.SharedAnswers?.canUse('multi');
    $('sentence-record').disabled = active ? !capturing : !model.ready || !ready || !configured;
    $('sentence-record').setAttribute('aria-pressed', String(capturing));
    $('sentence-record-label').textContent = capturing ? '말하기 완료' : active ? '처리 중…' : '문장 녹음 시작';
    $('sentence-cancel').hidden = !active;
    ['sentence-text', 'sentence-auto-end'].forEach(id => $(id).disabled = active || !!window.SharedAnswers?.busy);
    $('sentence-check').disabled = active || !model.ready || !configured;
    $('sentence-file').disabled = active || !model.ready || !ready || !configured;
    $('sentence-resend').disabled = active || !model.ready || !ready || !!window.SharedAnswers?.busy;
    $('sentence-history').querySelectorAll('button').forEach(button => { button.disabled = active; });
    document.body.classList.toggle('sentence-recording', capturing);
    window.TestModes?.syncControls();
    window.SharedAnswers?.syncControls();
  }
  async function poll() {
    clearTimeout(pollTimer);
    try {
      const response = await fetch('/api/sentence/status');
      if (!response.ok) throw Error('문장 판정 서버에 연결할 수 없습니다.');
      model = await response.json();
      const label = $('sentence-model-state');
      label.textContent = model.error || (model.ready ? '문장 판정 준비 완료 · 이 PC에서 처리' : model.available ? '문장 판정 모델을 불러오는 중입니다…' : '문장 모델 파일이 없습니다. 실행 안내에 따라 모델을 준비해 주세요.');
      label.className = `sentence-readiness ${model.error ? 'error' : model.ready ? 'ready' : ''}`;
      controls();
      if (!model.ready && !model.error) pollTimer = setTimeout(poll, 2000);
    } catch (error) {
      model.ready = false; controls();
      $('sentence-model-state').textContent = '서버 연결을 확인하고 있습니다…';
      pollTimer = setTimeout(poll, 4000);
    }
  }
  function clearRecovery() {
    if (recovery?.url) URL.revokeObjectURL(recovery.url);
    recovery = null; $('sentence-recovery').hidden = true;
    $('sentence-download').removeAttribute('href');
  }
  function resetResult() {
    $('sentence-summary').hidden = true;
    $('sentence-verdict').className = 'sentence-verdict';
    $('sentence-verdict-title').textContent = '두 가지 조건을 확인합니다';
    $('sentence-feedback').textContent = '녹음하거나 문장을 입력하면 결과가 여기에 표시됩니다.';
    $('sentence-heard').textContent = '—';
    $('sentence-correction').hidden = true; $('sentence-summary-corrected').hidden = true;
    ['grammar', 'meaning'].forEach(axis => {
      $(`sentence-${axis}`).textContent = '판정 전';
      $(`sentence-${axis}-card`).className = 'sentence-check-card';
      $(`sentence-${axis}-detail`).textContent = axis === 'grammar' ? '한 문장으로 완성되었는지 확인합니다.' : '정답에 담긴 내용과 조건을 확인합니다.';
    });
    $('sentence-playback').pause(); $('sentence-playback').removeAttribute('src'); $('sentence-playback').hidden = true;
    $('sentence-result-reference').textContent = ''; $('sentence-meta').textContent = ''; $('sentence-debug').hidden = true;
  }
  function render(answer, record = null) {
    $('sentence-verdict').className = `sentence-verdict ${answer.decision}`;
    $('sentence-verdict-title').textContent = decisionLabels[answer.decision] || '판정 결과';
    $('sentence-feedback').textContent = answer.feedback;
    const correction = record?.correction, changed = !!correction?.changed;
    const original = record ? record.prediction.text : answer.utterance;
    $('sentence-heard-label').textContent = record ? (changed ? '원래 인식된 문장' : '인식된 문장') : '직접 입력한 문장';
    $('sentence-heard').textContent = original || '(인식된 문장 없음)';
    $('sentence-correction').hidden = !changed;
    $('sentence-corrected').textContent = changed ? correction.text : '';
    $('sentence-correction-detail').textContent = changed
      ? `${correction.changes.map(item => `${item.heard} → ${item.replacement}`).join(' · ')} · 공통 단어의 발음 매칭으로 보정` : '';
    const labels = { pass: '성립', fail: '확인 필요', match: '충족', nonmatch: '차이 있음', uncertain: '보류', not_evaluated: '판정 안 함' };
    $('sentence-summary').hidden = false;
    $('sentence-summary').className = `sentence-summary ${answer.decision}`;
    $('sentence-summary-title').textContent = decisionLabels[answer.decision] || '판정 결과';
    $('sentence-summary-heard').textContent = `${record ? '인식' : '입력'}: ${original || '(말소리 없음)'}`;
    $('sentence-summary-corrected').hidden = !changed;
    $('sentence-summary-corrected').textContent = changed ? `보정 후 판정: ${correction.text}` : '';
    $('sentence-summary-checks').textContent = `문장 성립: ${labels[answer.grammar.decision]} · 의미 충족: ${labels[answer.meaning.decision]}`;
    $('sentence-summary-feedback').textContent = answer.feedback;
    for (const axis of ['grammar', 'meaning']) {
      const value = answer[axis], ok = ['pass', 'match'].includes(value.decision);
      $(`sentence-${axis}`).textContent = labels[value.decision] || '확인 필요';
      $(`sentence-${axis}-card`).className = `sentence-check-card ${ok ? 'pass' : ['fail', 'nonmatch'].includes(value.decision) ? 'fail' : ''}`;
      $(`sentence-${axis}-detail`).textContent = axis === 'grammar'
        ? ({ complete: '완성된 문장으로 인식했습니다.', incomplete: '문장 끝맺음이 더 필요한 것으로 보입니다.', ill_formed: '문장 연결을 다시 확인해 주세요.' }[value.label] || '입력 상태를 확인해 주세요.')
        : value.decision === 'match' ? '정답의 내용과 조건을 충족하는 것으로 판단했습니다.' : value.decision === 'nonmatch' ? '정답의 내용이나 조건과 차이가 있는 것으로 보입니다.' : '의미 충족 여부를 확정하지 못했습니다.';
      $(`sentence-${axis}-score`).textContent = value.score == null ? '—' : `${value.score.toFixed(3)} / 통과 기준 ${value.threshold.toFixed(2)}`;
    }
    $('sentence-result-reference').textContent = `비교한 정답: ${answer.reference}`;
    $('sentence-debug').hidden = answer.grammar.score == null;
    $('sentence-meta').textContent = record
      ? `전체 녹음 ${record.prediction.audio_seconds.toFixed(1)}초 · 음성 인식 ${record.prediction.inference_seconds.toFixed(2)}초 · 문장 판정 ${answer.inference_seconds.toFixed(2)}초`
      : `문장 판정 ${answer.inference_seconds.toFixed(2)}초 · 음성 인식 없이 시험`;
    $('sentence-playback').pause(); $('sentence-playback').hidden = !record;
    if (record) $('sentence-playback').src = record.audio_url;
    else $('sentence-playback').removeAttribute('src');
  }
  async function loadHistory() {
    const generation = ++historyGeneration;
    try {
      const response = await fetch('/api/history?mode=multi');
      if (!response.ok) return;
      const data = await response.json();
      if (generation !== historyGeneration) return;
      $('sentence-history-count').textContent = data.total;
      const parent = $('sentence-history'); parent.replaceChildren();
      if (!data.items.length) {
        const empty = document.createElement('div'); empty.className = 'history-empty';
        empty.textContent = '문장을 녹음하면 기록이 여기에 쌓입니다.'; parent.append(empty);
      }
      for (const item of data.items) {
        const button = document.createElement('button'); button.className = 'history-item'; button.disabled = !!state?.active;
        const line = document.createElement('div'); line.className = 'history-line';
        const title = document.createElement('strong'); title.textContent = item.prediction.text || '(말소리 없음)';
        const badge = document.createElement('span'); badge.className = 'mini-badge'; badge.textContent = decisionLabels[item.sentence.decision];
        line.append(title, badge);
        const detail = document.createElement('p'); detail.textContent = `${new Date(item.created_at).toLocaleTimeString('ko-KR', { hour: '2-digit', minute: '2-digit' })} · ${item.reference}${item.correction?.changed ? ' · 단어 보정' : ''}`;
        button.append(line, detail); parent.append(button);
        button.onclick = () => { if (state?.active) return; render(item.sentence, item); $('sentence-result-heading').scrollIntoView({ behavior: 'smooth', block: 'center' }); };
      }
    } catch (error) { console.warn('Sentence history unavailable', error); }
  }
  function stopDevice(s) {
    s.capturing = false;
    clearInterval(s.timer); clearTimeout(s.limitTimer); cancelAnimationFrame(s.animation);
    s.stream?.getTracks().forEach(track => track.stop());
    if (s.worklet) { s.worklet.port.onmessage = null; s.worklet.disconnect(); }
    if (s.context && s.context.state !== 'closed') void s.context.close().catch(() => {});
    drawing.clearRect(0, 0, canvas.width, canvas.height);
  }
  function finish(s) {
    stopDevice(s); s.active = false;
    if (state === s) { $('sentence-state').textContent = decisionLabels[s.resultDecision] || '준비'; controls(); }
  }
  function cancel() {
    const s = state;
    if (!s?.active) return;
    s.cancelled = true; s.controller?.abort(); finish(s); state = null;
    resetResult(); note('이번 시험을 취소했습니다.'); controls();
  }
  async function request(s, path, body, json = false) {
    const controller = new AbortController(); s.controller = controller;
    const timeout = setTimeout(() => controller.abort(), 90000);
    try {
      const response = await fetch(path, { method: 'POST', body: json ? JSON.stringify(body) : body,
        headers: json ? { 'Content-Type': 'application/json' } : {}, signal: controller.signal });
      const answer = await response.json();
      if (!response.ok) throw Error(typeof answer.detail === 'string' ? answer.detail : '입력 문장과 파일을 확인해 주세요.');
      return answer;
    } finally { clearTimeout(timeout); s.controller = null; }
  }
  function failure(s, error) {
    if (s.cancelled || state !== s) return;
    note(error.name === 'NotAllowedError' ? '브라우저에서 마이크 사용을 허용해 주세요.'
      : error.name === 'AbortError' ? '응답 시간이 길어졌습니다. 다시 시도해 주세요.' : error.message, true);
    if (s.blob) {
      clearRecovery(); recovery = { blob: s.blob, reference: s.reference, answers: s.answers,
        id: s.id, endedBy: s.endedBy, url: URL.createObjectURL(s.blob) };
      $('sentence-download').href = recovery.url; $('sentence-recovery').hidden = false;
    }
  }
  async function submitAudio(s) {
    $('sentence-state').textContent = s.endedBy === 'silence' ? '말하기 종료 감지 · 판정 중' : '전체 문장 인식 · 두 조건 판정 중'; controls();
    try {
      const form = new FormData();
      form.append('file', s.blob, 'sentence.wav'); form.append('answers', JSON.stringify(s.answers));
      form.append('session_id', s.id); form.append('ended_by', s.endedBy);
      const record = await request(s, '/api/sentence/audio', form);
      if (state !== s || s.cancelled) return;
      s.resultDecision = record.sentence.decision;
      render(record.sentence, record); clearRecovery(); note(); void loadHistory();
      $('sentence-summary').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    } catch (error) { failure(s, error); }
    finally { finish(s); }
  }
  function stop(endedBy = 'manual') {
    const s = state;
    if (!s?.capturing) return;
    s.endedBy = endedBy;
    stopDevice(s);
    if (s.total < s.rate * .1) { finish(s); note('녹음이 너무 짧습니다. 문장을 말한 뒤 완료해 주세요.', true); return; }
    s.blob = wavBlob(s.buffers, s.rate); s.buffers = [];
    void submitAudio(s);
  }
  function draw(s) {
    if (!s.capturing) return;
    const data = new Uint8Array(s.analyser.fftSize); s.analyser.getByteTimeDomainData(data);
    drawing.clearRect(0, 0, canvas.width, canvas.height); drawing.strokeStyle = '#15918d'; drawing.lineWidth = 1.6; drawing.beginPath();
    data.forEach((v, i) => { const x = i * canvas.width / (data.length - 1), y = 26 + (v - 128) / 128 * 25; i ? drawing.lineTo(x, y) : drawing.moveTo(x, y); });
    drawing.stroke(); s.animation = requestAnimationFrame(() => draw(s));
  }
  async function start() {
    if (state?.active || !model.ready || !ready || !window.SharedAnswers?.canUse('multi')) return;
    if (!navigator.mediaDevices?.getUserMedia) { note('Edge 또는 Chrome에서 마이크를 사용해 주세요.', true); return; }
    const answers = await window.SharedAnswers.ensureSaved(); if (!answers) return;
    clearRecovery(); resetResult(); note();
    const s = state = { active: true, capturing: false, buffers: [], total: 0, reference: answers.reference, answers,
      autoEnd: $('sentence-auto-end').checked, id: crypto.randomUUID().replaceAll('-', '') };
    $('sentence-state').textContent = '마이크 연결 중'; $('sentence-time').textContent = '0.0 / 15초'; controls();
    try {
      s.stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
      if (s.cancelled || state !== s) { stopDevice(s); return; }
      s.context = new AudioContext(); await s.context.resume(); s.rate = s.context.sampleRate;
      s.endpoint = s.autoEnd ? new SentenceEndpoint(s.rate) : null;
      await s.context.audioWorklet.addModule('/assets/pcm-recorder.js');
      if (s.cancelled || state !== s) { stopDevice(s); return; }
      const source = s.context.createMediaStreamSource(s.stream);
      s.analyser = s.context.createAnalyser(); s.analyser.fftSize = 512;
      s.worklet = new AudioWorkletNode(s.context, 'pcm-recorder');
      const mute = s.context.createGain(); mute.gain.value = 0;
      source.connect(s.analyser); source.connect(s.worklet); s.worklet.connect(mute); mute.connect(s.context.destination);
      s.worklet.port.onmessage = event => {
        if (!s.capturing) return;
        const remaining = Math.round(s.rate * 15) - s.total;
        const samples = new Float32Array(event.data).slice(0, remaining);
        s.buffers.push(samples); s.total += samples.length;
        if (s.endpoint?.push(samples)) stop('silence');
        else if (s.total >= Math.round(s.rate * 15)) stop('limit');
      };
      s.stream.getAudioTracks().forEach(track => track.addEventListener('ended', () => { if (s.capturing) stop('device'); }));
      s.capturing = true; s.started = performance.now();
      s.timer = setInterval(() => { $('sentence-time').textContent = `${Math.min(15, s.total / s.rate).toFixed(1)} / 15초`; }, 100);
      s.limitTimer = setTimeout(() => stop('limit'), 15500);
      $('sentence-state').textContent = s.autoEnd ? '듣는 중 · 말을 마친 뒤 잠시 기다려 주세요' : '녹음 중 · 말을 마치면 완료를 누르세요'; controls(); draw(s);
    } catch (error) { failure(s, error); finish(s); }
  }
  async function textTrial() {
    if (state?.active || !model.ready || !window.SharedAnswers?.canUse('multi')) return;
    const utterance = $('sentence-text').value.trim();
    if (!utterance) { note('시험할 문장을 입력해 주세요.', true); $('sentence-text').focus(); return; }
    const answers = await window.SharedAnswers.ensureSaved(); if (!answers) return;
    clearRecovery(); resetResult(); note();
    const s = state = { active: true }; $('sentence-state').textContent = '두 조건 판정 중'; controls();
    try {
      const answer = await request(s, '/api/sentence/text', { answers, utterance }, true);
      if (state === s && !s.cancelled) { s.resultDecision = answer.decision; render(answer); }
    } catch (error) { failure(s, error); }
    finally { finish(s); }
  }
  $('sentence-record').onclick = () => state?.capturing ? stop() : void start();
  $('sentence-cancel').onclick = cancel;
  $('sentence-auto-end').onchange = () => {
    $('sentence-record-help').textContent = $('sentence-auto-end').checked
      ? '문장을 말한 뒤 약 1.5초 쉬면 자동으로 판정합니다. 직접 끝내려면 말하기 완료를 누르세요. 최대 15초까지 녹음합니다.'
      : '문장을 끝까지 말한 다음 말하기 완료를 누르세요. 최대 15초까지 녹음합니다.';
  };
  $('sentence-check').onclick = textTrial;
  $('sentence-file').onchange = async () => {
    const file = $('sentence-file').files[0]; $('sentence-file').value = '';
    if (!file || state?.active || !window.SharedAnswers?.canUse('multi')) return;
    if (file.size > 16 * 1024 * 1024) { note('16MB 이하의 WAV 파일을 선택해 주세요.', true); return; }
    const answers = await window.SharedAnswers.ensureSaved(); if (!answers) return;
    clearRecovery(); resetResult(); note();
    const s = state = { active: true, blob: file, reference: answers.reference, answers,
      endedBy: 'upload', id: crypto.randomUUID().replaceAll('-', '') };
    void submitAudio(s);
  };
  $('sentence-resend').onclick = () => {
    if (!recovery || state?.active) return;
    const s = state = { active: true, ...recovery };
    note(); void submitAudio(s);
  };
  $('sentence-reference').addEventListener('input', () => { if (!state?.active) { resetResult(); clearRecovery(); note(); } });
  window.addEventListener('beforeunload', () => { if (state) { state.cancelled = true; stopDevice(state); state.controller?.abort(); } clearRecovery(); });
  return { get active() { return !!state?.active; }, syncControls: controls,
    activate() { if (!activated) { activated = true; void poll(); } void loadHistory(); } };
})();
