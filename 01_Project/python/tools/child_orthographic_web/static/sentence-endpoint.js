'use strict';

// A local pause detector, independent of the reference and recognition result.
// Measure audio samples (not wall time) so a suspended tab cannot invent silence.
globalThis.SentenceEndpoint = class SentenceEndpoint {
  constructor(rate, pauseSeconds = 1.5) {
    this.frameSize = Math.round(rate * .02);
    this.pauseFrames = Math.ceil(pauseSeconds / .02);
    this.samples = 0; this.squares = 0; this.frames = 0;
    this.noise = .001; this.loudRun = 0; this.speechFrames = 0;
    this.lastSpeech = 0; this.ended = false;
  }

  push(chunk) {
    if (this.ended) return true;
    for (const value of chunk) {
      this.squares += value * value;
      if (++this.samples < this.frameSize) continue;
      const rms = Math.sqrt(this.squares / this.samples);
      this.samples = 0; this.squares = 0; this.frames++;
      const threshold = Math.max(.006, this.noise * 3);
      if (rms >= threshold) {
        // A single click must not start a sentence or indefinitely extend it.
        if (++this.loudRun >= 3) {
          this.speechFrames++; this.lastSpeech = this.frames;
        }
      } else {
        this.loudRun = 0;
        this.noise += (rms - this.noise) * .02;
      }
      if (this.speechFrames >= 8 && this.frames - this.lastSpeech >= this.pauseFrames) {
        this.ended = true; return true;
      }
    }
    return false;
  }
};

if (typeof module !== 'undefined') module.exports = globalThis.SentenceEndpoint;
