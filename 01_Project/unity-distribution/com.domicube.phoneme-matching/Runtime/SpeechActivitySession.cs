using System;
using System.Collections.Generic;

namespace DomiCube.PhonemeMatching
{
    /// <summary>One sequential, nonblocking Silero step. Implementations own their tensors/jobs.</summary>
    public interface ISpeechActivityBackend : IDisposable
    {
        void Schedule(float[] input576, float[] state256);
        bool TryComplete(out float probability, float[] nextState256);
    }

    /// <summary>Optional bounded job chain. Inputs remain owned by the session until completion.</summary>
    public interface IBatchedSpeechActivityBackend : ISpeechActivityBackend
    {
        int MaximumBatchSize { get; }
        void ScheduleBatch(float[][] inputs576, bool[] resetState, int count, float[] initialState256);
        bool TryCompleteBatch(float[] probabilities, float[] nextState256);
    }

    public sealed class SpeechActivitySettings
    {
        public float SpeechThreshold { get; }
        public float ReleaseThreshold { get; }
        public int MinimumSpeechSamples { get; }
        public int MaximumSamples { get; }
        public SpeechActivitySettings(float speechThreshold = .5f, float releaseThreshold = .35f,
            int minimumSpeechSamples = 1536, int maximumSamples = 16000 * 120)
        {
            if (!(speechThreshold > 0 && speechThreshold <= 1) || !(releaseThreshold > 0 && releaseThreshold <= speechThreshold)
                || minimumSpeechSamples < 1 || maximumSamples < 512) throw new ArgumentOutOfRangeException();
            SpeechThreshold = speechThreshold; ReleaseThreshold = releaseThreshold;
            MinimumSpeechSamples = minimumSpeechSamples; MaximumSamples = maximumSamples;
        }
    }

    /// <summary>Immutable evidence. This describes speech presence, not speaker identity or correctness.</summary>
    public sealed class SpeechActivityResult
    {
        public const string Pending = "pending", Incorrect = "incorrect", NoResponse = "no_response",
            Uncertain = "uncertain", Error = "error";
        public string Outcome { get; }
        public string Reason { get; }
        public bool Complete { get; }
        public int ReceivedSamples { get; }
        public int ProcessedSamples { get; }
        public int SpeechSamples { get; }
        public int LongestSpeechSamples { get; }
        public float PeakProbability { get; }
        public float ClippedFraction { get; }
        public SpeechActivitySettings Settings { get; }
        public double SpeechSeconds => SpeechSamples / 16000.0;
        public SpeechActivityResult(string outcome, string reason, bool complete, int received, int processed,
            int speech, int longest, float peak, float clippedFraction, SpeechActivitySettings settings)
        {
            Outcome = outcome; Reason = reason; Complete = complete; ReceivedSamples = received;
            ProcessedSamples = processed; SpeechSamples = speech; LongestSpeechSamples = longest;
            PeakProbability = peak; ClippedFraction = clippedFraction; Settings = settings;
        }
    }

    /// <summary>
    /// Main-thread streaming evidence over a whole answer, independent of STT's rolling window.
    /// Audio is copied for analysis only. Pause ends a segment, never concatenating unrelated recurrent context.
    /// Tick polls old jobs and schedules at most four 32 ms chunks; it never waits for a result.
    /// </summary>
    public sealed class SpeechActivitySession : IDisposable
    {
        const int Chunk = 512, Context = 64;
        sealed class Frame { public float[] Audio; public int Count; public bool Reset; }
        readonly ISpeechActivityBackend _backend;
        readonly IBatchedSpeechActivityBackend _batchBackend;
        readonly SpeechActivitySettings _settings;
        readonly Queue<Frame> _frames = new Queue<Frame>();
        readonly float[] _partial = new float[Chunk], _context = new float[Context], _state = new float[256];
        readonly float[] _discardState = new float[256];
        readonly Frame[] _pending;
        readonly float[][] _inputs;
        readonly bool[] _resets;
        readonly float[] _probabilities;
        int _pendingCount;
        int _generation, _pendingGeneration, _partialCount, _received, _processed, _speech, _run, _longest, _clipped;
        float _peak;
        bool _nextReset = true, _closed, _disposed;
        string _error;
        public bool IsComplete => _closed && _pendingCount == 0 && _frames.Count == 0 && _partialCount == 0 && _processed == _received;
        public bool HasPendingWork => _pendingCount != 0 || _frames.Count != 0;
        public int ReceivedSamples => _received;
        public int ProcessedSamples => _processed;

        public SpeechActivitySession(ISpeechActivityBackend backend, SpeechActivitySettings settings = null)
        {
            _backend = backend ?? throw new ArgumentNullException(nameof(backend));
            _settings = settings ?? new SpeechActivitySettings();
            _batchBackend = backend as IBatchedSpeechActivityBackend;
            int capacity = _batchBackend == null ? 1 : Math.Min(4, _batchBackend.MaximumBatchSize);
            if (capacity < 1) throw new ArgumentOutOfRangeException(nameof(backend));
            _pending = new Frame[capacity]; _inputs = new float[capacity][];
            _resets = new bool[capacity]; _probabilities = new float[capacity];
            for (int i = 0; i < capacity; i++) _inputs[i] = new float[Chunk + Context];
        }

        public void Reset()
        {
            ThrowIfDisposed();
            // Do not touch tensors or buffers used by a still-running job. Tick drains its stale output first.
            _generation++; _frames.Clear(); _partialCount = 0;
            _received = _processed = _speech = _run = _longest = _clipped = 0;
            _peak = 0; _error = null; _closed = false; _nextReset = true;
        }
        public void Append(float[] pcm16kMono)
        {
            ThrowIfDisposed();
            if (_closed) throw new InvalidOperationException("Speech activity input is already closed.");
            if (pcm16kMono == null) throw new ArgumentNullException(nameof(pcm16kMono));
            if (_error != null) return;
            if (pcm16kMono.Length > _settings.MaximumSamples - _received)
            { Fail("speech_activity_capacity_exceeded"); return; }
            foreach (float sample in pcm16kMono)
            {
                if (float.IsNaN(sample) || float.IsInfinity(sample)) { Fail("invalid_pcm"); return; }
                _received++;
                if (Math.Abs(sample) >= .99f) _clipped++;
                _partial[_partialCount++] = sample;
                if (_partialCount == Chunk) EnqueuePartial();
            }
        }
        void EnqueuePartial()
        {
            if (_partialCount == 0) return;
            var data = new float[Chunk];
            Array.Copy(_partial, data, _partialCount);
            _frames.Enqueue(new Frame { Audio = data, Count = _partialCount, Reset = _nextReset });
            _nextReset = false; _partialCount = 0;
        }
        public void EndSegment()
        {
            ThrowIfDisposed();
            EnqueuePartial(); _nextReset = true;
        }
        public void CompleteInput() { EndSegment(); _closed = true; }
        public void Fail(string reason) { _error = string.IsNullOrEmpty(reason) ? "speech_activity_failed" : reason; }

        public void Tick()
        {
            ThrowIfDisposed();
            try
            {
                if (_pendingCount != 0)
                {
                    bool current = _pendingGeneration == _generation;
                    var state = current ? _state : _discardState;
                    if (_batchBackend != null)
                    {
                        if (!_batchBackend.TryCompleteBatch(_probabilities, state)) return;
                    }
                    else if (!_backend.TryComplete(out _probabilities[0], state)) return;
                    int completed = _pendingCount; _pendingCount = 0;
                    for (int i = 0; i < completed; i++)
                    {
                        var frame = _pending[i]; _pending[i] = null;
                        if (!current || _error != null) continue;
                        float probability = _probabilities[i];
                        if (float.IsNaN(probability) || float.IsInfinity(probability) || probability < 0 || probability > 1)
                        { Fail("invalid_speech_probability"); return; }
                        if (frame.Reset) _run = 0;
                        _processed += frame.Count; _peak = Math.Max(_peak, probability);
                        bool voiced = probability >= (_run > 0 ? _settings.ReleaseThreshold : _settings.SpeechThreshold);
                        _run = voiced ? _run + frame.Count : 0;
                        if (voiced) _speech += frame.Count;
                        _longest = Math.Max(_longest, _run);
                    }
                }
                if (_error != null || _frames.Count == 0) return;
                _pendingCount = Math.Min(_pending.Length, _frames.Count);
                for (int i = 0; i < _pendingCount; i++)
                {
                    var next = _frames.Dequeue(); _pending[i] = next; _resets[i] = next.Reset;
                    if (next.Reset) Array.Clear(_context, 0, Context);
                    Array.Copy(_context, _inputs[i], Context);
                    Array.Copy(next.Audio, 0, _inputs[i], Context, Chunk);
                    Array.Copy(next.Audio, Chunk - Context, _context, 0, Context);
                }
                _pendingGeneration = _generation;
                if (_batchBackend != null) _batchBackend.ScheduleBatch(_inputs, _resets, _pendingCount, _state);
                else
                {
                    if (_resets[0]) Array.Clear(_state, 0, _state.Length);
                    _backend.Schedule(_inputs[0], _state);
                }
            }
            catch (Exception e) { Fail(e.GetType().Name + ": " + e.Message); }
        }

        public SpeechActivityResult Snapshot()
        {
            float clipped = _received == 0 ? 0 : _clipped / (float)_received;
            string outcome, reason;
            if (_error != null) { outcome = SpeechActivityResult.Error; reason = _error; }
            else if (!IsComplete) { outcome = SpeechActivityResult.Pending; reason = "analysis_pending"; }
            else if (_received == 0) { outcome = SpeechActivityResult.Error; reason = "no_audio_captured"; }
            else if (clipped > .05f) { outcome = SpeechActivityResult.Uncertain; reason = "excessive_clipping"; }
            else if (_longest >= _settings.MinimumSpeechSamples) { outcome = SpeechActivityResult.Incorrect; reason = "speech_without_confirmed_answer"; }
            else if (_peak >= _settings.SpeechThreshold) { outcome = SpeechActivityResult.Uncertain; reason = "speech_too_brief"; }
            else { outcome = SpeechActivityResult.NoResponse; reason = "no_speech_detected"; }
            return new SpeechActivityResult(outcome, reason, IsComplete, _received, _processed,
                _speech, _longest, _peak, clipped, _settings);
        }
        void ThrowIfDisposed() { if (_disposed) throw new ObjectDisposedException(nameof(SpeechActivitySession)); }
        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true; _frames.Clear(); _backend.Dispose();
        }
    }
}
