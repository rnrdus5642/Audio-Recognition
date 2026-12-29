"""Restore only settings written by a browser QA run, preserving concurrent edits."""
import json
from urllib.request import Request, urlopen


class AnswerSettingsBackup:
    def __init__(self, base):
        self.url = base + '/api/answers'
        self.original = self.read()
        self.last_written = None

    def read(self):
        with urlopen(self.url, timeout=10) as response:
            return json.load(response)

    async def observe(self, response):
        if response.url == self.url and response.request.method == 'PUT' and response.status == 200:
            self.last_written = await response.json()

    def restore(self):
        if self.last_written is None:
            return 'no settings written'
        current = self.read()
        if current != self.last_written:
            return 'preserved newer settings from another client'
        payload = {**self.original, 'revision': current['revision']}
        request = Request(self.url, data=json.dumps(payload, ensure_ascii=False).encode('utf-8'),
                          method='PUT', headers={'Content-Type': 'application/json'})
        with urlopen(request, timeout=10) as response:
            restored = json.load(response)
        assert {**restored, 'revision': self.original['revision']} == self.original
        return 'restored original answer settings'
