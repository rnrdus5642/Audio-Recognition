const test = require('node:test');
const assert = require('node:assert/strict');
const Endpoint = require('./static/sentence-endpoint.js');

function feed(detector, rate, seconds, volume = 0, chunkSize = 128) {
  const samples = new Float32Array(Math.round(seconds * rate));
  for (let i = 0; i < samples.length; i++) samples[i] = volume * Math.sin(2 * Math.PI * 200 * i / rate);
  for (let i = 0; i < samples.length; i += chunkSize) {
    if (detector.push(samples.subarray(i, i + chunkSize))) return true;
  }
  return false;
}

test('silence and isolated clicks never complete an utterance', () => {
  const d = new Endpoint(48000);
  assert.equal(feed(d, 48000, 5), false);
  assert.equal(feed(d, 48000, .02, .2), false);
  assert.equal(feed(d, 48000, 8, .001), false);
});

test('waits through a short pause and ends after the final quiet interval', () => {
  const d = new Endpoint(48000);
  assert.equal(feed(d, 48000, .4, .001), false);
  assert.equal(feed(d, 48000, 1, .03), false);
  assert.equal(feed(d, 48000, 1, .001), false);
  assert.equal(feed(d, 48000, .8, .03), false);
  assert.equal(feed(d, 48000, 1.3, .001), false);
  assert.equal(feed(d, 48000, .3, .001), true);
});

test('continuing speech does not become a completed sentence at the limit', () => {
  const d = new Endpoint(48000);
  assert.equal(feed(d, 48000, 15, .03), false);
});

test('audio rate and transport chunk size do not change the pause requirement', () => {
  for (const rate of [16000, 44100, 48000]) {
    for (const chunk of [128, 997, 4096]) {
      const d = new Endpoint(rate);
      assert.equal(feed(d, rate, .6, .03, chunk), false);
      assert.equal(feed(d, rate, 1.4, 0, chunk), false);
      assert.equal(feed(d, rate, .2, 0, chunk), true);
    }
  }
});
