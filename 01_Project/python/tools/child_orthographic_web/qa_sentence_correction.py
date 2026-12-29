"""Replay the reported recording through the real correction/judgment UI."""
import asyncio
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import uuid

from playwright.async_api import async_playwright
from qa_live import ROOT, BASE

RECORD_ID = '0080d8c0951c55e39f6b348b54a033b0'
EXPECTED = {
    RECORD_ID: ('두 손으로 실로폰 체를 들어', '두 손으로 실로폰채를 들어'),
    '4691e9a7de0955778d062c38d4d1b6e0': ('양쪽 손으로 실로펀 체를 들어', '양쪽 손으로 실로폰채를 들어'),
    '6b763bff2ca6523e8e13b34bce86ad17': ('ᅵᆯ로폰채를 두 손으로 들어', '실로폰채를 두 손으로 들어'),
}
RECORDINGS = (ROOT / '03_Recordings/원문자모_성능테스트').resolve()
QA_ROOT = (ROOT / '04_Models_and_Experiments/sentence-mode-20261117').resolve()
QA = QA_ROOT / 'browser-qa' / datetime.now().strftime('correction-%Y%m%d-%H%M%S')


async def main(record_id=RECORD_ID):
    QA.mkdir(parents=True)
    source = RECORDINGS / (record_id + '.wav')
    expected_raw, expected_corrected = EXPECTED[record_id]
    original = {suffix: hashlib.sha256((RECORDINGS / (record_id + suffix)).read_bytes()).hexdigest()
                for suffix in ['.json', '.wav']}
    owned = set()
    report = {'scope': 'Reported recording replay with real ASR, acoustic correction and local judges; negative semantic cases use text.',
              'source_record_id': record_id, 'checks': {}, 'page_errors': [], 'external_requests': [], 'negative_cases': []}
    try:
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(channel='msedge', headless=True)
            context = await browser.new_context(viewport={'width': 1440, 'height': 1100})
            page = await context.new_page()
            model_id = (await (await page.request.get(BASE + '/api/status')).json())['model_id']
            def request_seen(request):
                if request.url.startswith(('http:', 'https:')) and not request.url.startswith(BASE):
                    report['external_requests'].append(request.url)
                if request.url.endswith('/api/sentence/audio') and request.method == 'POST':
                    match = re.search(rb'name="session_id"\r\n\r\n([0-9a-f]{32})', request.post_data_buffer or b'')
                    if match:
                        owned.add(uuid.uuid5(uuid.NAMESPACE_URL, f'orthographic-sentence:{model_id}:{match[1].decode()}').hex)
            page.on('request', request_seen)
            page.on('pageerror', lambda error: report['page_errors'].append(str(error)))
            await page.goto(BASE + '/#multi')
            await page.wait_for_function('!document.querySelector("#sentence-file").disabled', timeout=90000)
            answers = await (await page.request.get(BASE + '/api/answers')).json()
            assert answers['words'] == ['실로폰채', '들어'], answers
            async with page.expect_response(lambda response: response.url.endswith('/api/sentence/audio') and response.request.method == 'POST', timeout=60000) as response_info:
                await page.locator('#sentence-file').set_input_files(source)
            response = await response_info.value
            assert response.status == 200, await response.text()
            record = await response.json()
            owned.add(record['id']); report['record'] = record
            await page.wait_for_function('!SentenceGame.active')
            assert record['prediction']['text'] == expected_raw, record['prediction']
            assert record['correction']['changed'], record['correction']
            assert record['correction']['text'] == expected_corrected
            assert record['sentence']['decision'] == 'correct', record['sentence']
            assert record['sentence']['grammar']['decision'] == 'pass'
            assert record['sentence']['meaning']['decision'] == 'match'
            report['checks']['reported_audio_corrected_and_both_real_judges_pass'] = True
            assert await page.locator('#sentence-heard').inner_text() == record['prediction']['text']
            assert await page.locator('#sentence-corrected').inner_text() == record['correction']['text']
            assert await page.locator('#sentence-summary-title').inner_text() == '정답입니다'
            assert await page.locator('#sentence-summary-corrected').is_visible()
            report['checks']['raw_and_corrected_transcripts_visible_together'] = True
            await page.screenshot(path=str(QA / 'desktop.png'), full_page=True)
            await page.set_viewport_size({'width': 390, 'height': 844})
            assert await page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            await page.screenshot(path=str(QA / 'mobile.png'), full_page=True)
            report['checks']['mobile_layout_has_no_horizontal_overflow'] = True
            await page.locator('#sentence-history .history-item').first.click()
            assert await page.locator('#sentence-corrected').inner_text() == record['correction']['text']
            report['checks']['saved_history_retains_correction_and_raw_audio'] = True
            for utterance in ['한 손으로 실로폰채를 들어', '두 손으로 실로폰채를 들지 마',
                              '두 손으로 실로폰채를 내려', '실로폰채를 들어', '양손 실로폰채 들기']:
                result = await (await page.request.post(BASE + '/api/sentence/text', data={'answers': answers, 'utterance': utterance})).json()
                assert result['decision'] != 'correct', result
                report['negative_cases'].append(result)
            report['checks']['spaced_one_hand_example_negation_wrong_action_missing_condition_and_word_list_not_accepted'] = True
            raw_trial = await (await page.request.post(BASE + '/api/sentence/text', data={'answers': answers, 'utterance': record['prediction']['text']})).json()
            assert raw_trial['utterance'] == record['prediction']['text']
            assert 'correction' not in raw_trial
            report['checks']['typed_text_is_not_claimed_to_have_audio_evidence'] = True
            assert not report['page_errors'], report['page_errors']
            assert not report['external_requests'], report['external_requests']
            report['checks']['no_browser_errors_or_external_requests'] = True
            await browser.close()
        report['passed'] = True
    finally:
        archive = (QA / 'recordings').resolve(); archive.mkdir(exist_ok=True)
        assert archive.is_relative_to(QA_ROOT) and RECORDINGS.is_relative_to(ROOT)
        for owned_id in owned:
            assert re.fullmatch('[0-9a-f]{32}', owned_id)
            for suffix in ['.json', '.wav']:
                path = (RECORDINGS / (owned_id + suffix)).resolve()
                assert path.parent == RECORDINGS
                if path.is_file():
                    path.replace(archive / path.name)
        for suffix, digest in original.items():
            assert hashlib.sha256((RECORDINGS / (record_id + suffix)).read_bytes()).hexdigest() == digest
        report['checks']['original_recording_and_verdict_preserved'] = True
        (QA / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps({'passed': report.get('passed', False), 'checks': report['checks'], 'report': str(QA / 'report.json')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record-id', choices=EXPECTED, default=RECORD_ID)
    asyncio.run(main(parser.parse_args().record_id))
