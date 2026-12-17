"""Real local-model browser QA. Synthetic voice exercises plumbing, not child accuracy."""
import argparse
import asyncio
from datetime import datetime
import json
from pathlib import Path
import re
import uuid
import wave

from playwright.async_api import async_playwright
from qa_live import ROOT, BASE, TRACKS
from qa_answer_settings import AnswerSettingsBackup

MODEL_ROOT = ROOT / '04_Models_and_Experiments/sentence-mode-20261117'
QA = MODEL_ROOT / 'browser-qa' / datetime.now().strftime('run-%Y%m%d-%H%M%S')


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--speech', type=Path, default=MODEL_ROOT / 'qa-sentence-tts.wav')
    args = parser.parse_args()
    QA.mkdir(parents=True)
    with wave.open(str(args.speech), 'rb') as reader:
        rate, speech = reader.getframerate(), reader.readframes(reader.getnframes())
        assert reader.getsampwidth() == 2 and reader.getnchannels() == 1
    fixture = QA / 'microphone.wav'
    with wave.open(str(fixture), 'wb') as writer:
        writer.setparams((1, 2, rate, 0, 'NONE', 'not compressed'))
        writer.writeframes(bytes(round(rate * .5) * 2) + speech + bytes(rate * 18 * 2))
    report = {'scope': 'browser integration with real ASR/judges and file microphone, not physical microphone or child accuracy',
              'speech_fixture': str(args.speech),
              'checks': {}, 'records': [], 'page_errors': [], 'external_requests': []}
    owned, pending_responses = set(), set()
    model_id = None
    settings_backup = AnswerSettingsBackup(BASE)

    async def record_seen(response):
        await settings_backup.observe(response)
        if response.url.endswith('/api/sentence/audio') and response.status == 200 and response.request.method == 'POST':
            value = await response.json()
            owned.add(value['id'])
            if not any(item['id'] == value['id'] for item in report['records']):
                report['records'].append(value)

    def response_seen(response):
        task = asyncio.create_task(record_seen(response))
        pending_responses.add(task)
        task.add_done_callback(pending_responses.discard)

    def request_seen(request):
        if request.url.startswith(('http:', 'https:')) and not request.url.startswith(BASE):
            report['external_requests'].append(request.url)
        if request.url.endswith('/api/sentence/audio') and request.method == 'POST':
            match = re.search(rb'name="session_id"\r\n\r\n([0-9a-f]{32})', request.post_data_buffer or b'')
            if match and model_id:
                session = match[1].decode('ascii')
                owned.add(uuid.uuid5(uuid.NAMESPACE_URL, f'orthographic-sentence:{model_id}:{session}').hex)

    async def done(page):
        await page.wait_for_function('!SentenceGame.active && !document.querySelector("#sentence-check").disabled', timeout=60000)
        if pending_responses:
            await asyncio.gather(*pending_responses)

    async def trial(page, text):
        await page.locator('#sentence-text').fill(text)
        await page.locator('#sentence-check').click()
        await done(page)
        assert await page.locator('#sentence-message').inner_text() == ''

    try:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(channel='msedge', headless=True, args=[
                '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream',
                f'--use-file-for-fake-audio-capture={fixture}', '--autoplay-policy=no-user-gesture-required'])
            context = await browser.new_context(viewport={'width': 1440, 'height': 1100}, permissions=['microphone'])
            await context.add_init_script(TRACKS)
            page = await context.new_page()
            page.on('pageerror', lambda error: report['page_errors'].append(str(error)))
            model_id = (await (await page.request.get(BASE + '/api/status')).json())['model_id']
            page.on('response', response_seen)
            page.on('request', request_seen)
            await page.goto(BASE + '/#multi')
            await page.wait_for_function('window.SharedAnswers && !SharedAnswers.busy')
            await page.locator('#game-targets').fill('양손, 실로폰채, 들어, 사과, 책')
            await page.locator('#sentence-reference').fill('양손으로 실로폰채를 들어')
            await page.wait_for_function('!document.querySelector("#sentence-record").disabled', timeout=90000)
            assert await page.locator('#mode-panel-multi').is_visible()
            assert await page.locator('#word-workspace').is_hidden()
            report['checks']['multi_hash_and_local_models_ready'] = True
            await trial(page, '실로폰채를 두 손으로 들어요')
            assert await page.locator('#sentence-verdict-title').inner_text() == '정답입니다'
            assert await page.locator('#sentence-grammar').inner_text() == '성립'
            assert await page.locator('#sentence-meaning').inner_text() == '충족'
            await page.screenshot(path=str(QA / 'desktop-correct.png'), full_page=True)
            await page.set_viewport_size({'width': 390, 'height': 844})
            assert await page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            await page.screenshot(path=str(QA / 'mobile-correct.png'), full_page=True)
            await page.set_viewport_size({'width': 1440, 'height': 1100})
            report['checks']['paraphrase_two_axes_and_mobile_layout'] = True
            await trial(page, '실로폰채를 들어')
            assert await page.locator('#sentence-grammar').inner_text() == '성립'
            assert await page.locator('#sentence-meaning').inner_text() == '차이 있음'
            await trial(page, '양손 실로폰채 들기')
            assert await page.locator('#sentence-grammar').inner_text() == '확인 필요'
            assert await page.locator('#sentence-verdict-title').inner_text() != '정답입니다'
            await trial(page, '실로폰채로 양손을 들어')
            assert await page.locator('#sentence-meaning').inner_text() == '차이 있음'
            report['checks']['missing_requirement_word_list_and_role_swap_not_accepted'] = True
            await page.locator('#sentence-reference').fill('공을 들어')
            assert await page.locator('#sentence-heard').inner_text() == '—'
            await page.locator('#sentence-reference').evaluate('element => { element.setSelectionRange(0, 1); element.dispatchEvent(new Event("select")); }')
            await page.locator('#answers-add-selection').click()
            assert '공' in await page.evaluate('SharedAnswers.words')
            await page.locator('#sentence-reference').fill('')
            await page.locator('#answers-word-buttons button').filter(has_text='실로폰채').click()
            assert await page.locator('#sentence-reference').input_value() == '실로폰채'
            await page.locator('#sentence-reference').fill('양손으로 실로폰채를 들어')
            report['checks']['new_reference_clears_old_result'] = True
            report['checks']['sentence_words_reused_in_bank_and_bank_words_inserted_in_sentence'] = True
            await page.locator('#mode-tab-double').click()
            assert await page.locator('#double-targets').is_visible()
            await page.locator('#double-target-first').select_option('사과')
            await page.locator('#double-target-second').select_option('책')
            assert await page.locator('#game-target-count').inner_text() == '6'
            assert await page.locator('#game-targets').is_visible()
            await page.locator('#mode-tab-single').click()
            assert await page.locator('#double-targets').is_hidden()
            assert await page.locator('#game-candidates span').all_inner_texts() == ['양손', '실로폰채', '들어', '사과', '책', '공']
            await page.locator('#mode-tab-double').click()
            assert await page.locator('#double-target-first').input_value() == '사과'
            await page.locator('#answers-save').click()
            await page.wait_for_function('!SharedAnswers.busy')
            await page.reload()
            await page.wait_for_function('window.SharedAnswers && !SharedAnswers.busy')
            assert await page.locator('#double-target-first').input_value() == '사과'
            assert await page.locator('#double-target-second').input_value() == '책'
            assert await page.locator('#sentence-reference').input_value() == '양손으로 실로폰채를 들어'
            assert '공' in await page.evaluate('SharedAnswers.words')
            report['checks']['one_word_bank_three_modes_and_reload_persistence'] = True
            await page.screenshot(path=str(QA / 'shared-answers-desktop.png'), full_page=True)
            await page.set_viewport_size({'width': 390, 'height': 844})
            assert await page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            await page.screenshot(path=str(QA / 'shared-answers-mobile.png'), full_page=True)
            await page.set_viewport_size({'width': 1440, 'height': 1100})
            await page.locator('#mode-tab-multi').click()
            await page.wait_for_function('!document.querySelector("#sentence-record").disabled', timeout=90000)
            report['checks']['existing_modes_switch_and_keep_inputs'] = True

            await page.locator('#sentence-record').click()
            await page.wait_for_function('document.querySelector("#sentence-record").getAttribute("aria-pressed")==="true"')
            assert await page.locator('#mode-tab-single').is_disabled()
            assert await page.locator('#sentence-reference').is_disabled()
            assert await page.locator('#game-targets').is_disabled()
            assert await page.locator('#answers-save').is_disabled()
            await page.wait_for_timeout(1000)
            await page.locator('#sentence-cancel').click()
            await done(page)
            assert await page.evaluate('qaTracks.length > 0 && qaTracks.every(t=>t.readyState==="ended")')
            assert len(report['records']) == 0
            report['checks']['cancel_stops_mic_without_request_and_locks_modes'] = True

            # Default flow: say the sentence once and wait, without clicking Done.
            assert await page.locator('#sentence-auto-end').is_checked()
            await page.locator('#sentence-record').click()
            await page.wait_for_function('document.querySelector("#sentence-record").getAttribute("aria-pressed")==="true"')
            await done(page)
            assert len(report['records']) == 1
            automatic = report['records'][-1]
            assert automatic['ended_by'] == 'silence', automatic
            assert automatic['answers']['words'] == ['양손', '실로폰채', '들어', '사과', '책', '공']
            assert automatic['answers']['double_targets'] == ['사과', '책']
            assert automatic['answers']['reference'] == automatic['reference']
            report['checks']['sentence_audio_keeps_entire_shared_answer_snapshot'] = True
            assert automatic['sentence']['decision'] == 'correct', automatic['sentence']
            assert automatic['prediction']['audio_seconds'] < 15
            assert await page.locator('#sentence-state').inner_text() == '정답입니다'
            assert await page.locator('#sentence-summary-title').inner_text() == '정답입니다'
            await page.wait_for_function('''() => {
                const r = document.querySelector('#sentence-summary').getBoundingClientRect();
                return r.top >= 0 && r.bottom <= innerHeight + 2;
            }''')
            assert await page.evaluate('qaTracks.every(t=>t.readyState==="ended")')
            report['checks']['default_auto_completion_accepts_whole_sentence_and_shows_result_in_view'] = True
            await page.screenshot(path=str(QA / 'automatic-result.png'), full_page=True)
            await page.locator('#sentence-auto-end').uncheck()

            await page.locator('#sentence-record').click()
            await page.wait_for_function('document.querySelector("#sentence-record").getAttribute("aria-pressed")==="true"')
            await page.wait_for_timeout(round((len(speech) / 2 / rate + 1.5) * 1000))
            await page.locator('#sentence-record').click()
            await done(page)
            assert await page.locator('#sentence-message').inner_text() == ''
            assert await page.evaluate('qaTracks.every(t=>t.readyState==="ended")')
            assert len(report['records']) == 2
            captured = report['records'][-1]
            assert captured['prediction']['audio_seconds'] > 2.5
            assert captured['ended_by'] == 'manual'
            assert captured['sentence']['input']['truncated'] is False
            assert await page.locator('#sentence-playback').is_visible()
            await page.locator('#sentence-history .history-item').first.wait_for(state='visible')
            report['checks']['whole_sentence_real_asr_manual_completion_and_playback'] = True
            await page.screenshot(path=str(QA / 'desktop-audio.png'), full_page=True)

            # An actual 15-second capture must stop and remain uncertain.
            await page.locator('#sentence-record').click()
            await page.wait_for_function('document.querySelector("#sentence-record").getAttribute("aria-pressed")==="true"')
            await done(page)
            capped = report['records'][-1]
            assert capped['ended_by'] == 'limit'
            assert capped['prediction']['audio_seconds'] <= 15
            assert capped['sentence']['decision'] != 'correct'
            assert await page.evaluate('qaTracks.every(t=>t.readyState==="ended")')
            report['checks']['duration_limit_never_accepted_and_mic_released'] = True

            # Force one transport failure, retaining the original blob/session for retry.
            async def fail_once(route):
                await route.fulfill(status=503, content_type='application/json', body='{"detail":"QA temporary failure"}')
            await page.route('**/api/sentence/audio', fail_once)
            await page.locator('#sentence-file').set_input_files(args.speech)
            await done(page)
            assert await page.locator('#sentence-recovery').is_visible()
            assert (await page.locator('#sentence-download').get_attribute('href')).startswith('blob:')
            await page.unroute('**/api/sentence/audio', fail_once)
            await page.locator('#sentence-resend').click()
            await done(page)
            assert await page.locator('#sentence-recovery').is_hidden()
            assert report['records'][-1]['ended_by'] == 'upload'
            report['checks']['wav_upload_error_preserves_audio_and_can_retry'] = True
            await page.locator('#sentence-history .history-item').first.click()
            assert '비교한 정답:' in await page.locator('#sentence-result-reference').inner_text()
            report['checks']['history_renders_original_reference_and_two_judgments'] = True
            assert not report['page_errors'], report['page_errors']
            assert not report['external_requests'], report['external_requests']
            report['checks']['no_browser_errors_or_remote_requests'] = True
            await browser.close()
    finally:
        if pending_responses:
            await asyncio.gather(*pending_responses, return_exceptions=True)
        report['settings_cleanup'] = settings_backup.restore()
        # Move only records this run created, keeping the user's real history clean.
        records = (ROOT / '03_Recordings/원문자모_성능테스트').resolve()
        archive = (QA / 'recordings').resolve(); archive.mkdir(exist_ok=True)
        assert archive.is_relative_to(MODEL_ROOT.resolve()) and records.is_relative_to(ROOT)
        for record_id in owned:
            assert len(record_id) == 32 and all(c in '0123456789abcdef' for c in record_id)
            for suffix in ['.json', '.wav']:
                source = (records / (record_id + suffix)).resolve()
                assert source.parent == records
                if source.is_file(): source.replace(archive / source.name)
        (QA / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps({'checks': report['checks'], 'page_errors': report['page_errors'], 'report': str(QA / 'report.json')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
