using System;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using Unity.Sentis;
using UnityEngine;

namespace DomiCube.PhonemeMatching.Unity
{
    /// <summary>Bundled Silero 6.3, 16 kHz, CPU jobs. No microphone ownership or STT audio edits.</summary>
    public sealed class SileroSpeechActivityBackend : IBatchedSpeechActivityBackend
    {
        public const string ModelVersion = "silero-6.3-16k-op15-sentis1";
        readonly Model _model;
        const int BatchCapacity = 4;
        public int MaximumBatchSize => BatchCapacity;
        readonly IWorker[] _workers = new IWorker[BatchCapacity];
        readonly Dictionary<string, Tensor> _inputs = new Dictionary<string, Tensor>();
        readonly TensorFloat[] _audio = new TensorFloat[BatchCapacity], _probabilities = new TensorFloat[BatchCapacity];
        readonly float[][] _singleInput = new float[1][];
        readonly bool[] _singleReset = new bool[1];
        readonly float[] _singleProbability = new float[1];
        TensorFloat _state, _zeroState, _nextState;
        int _pendingCount;
        bool _disposed;

        public SileroSpeechActivityBackend()
        {
            var asset = Resources.Load<TextAsset>("DomiCube/SileroVad16k");
            if (asset == null) throw new InvalidOperationException("Silero 발화 감지 모델이 패키지에 없습니다.");
            try
            {
                // Sentis 1.2's public stream loader requires FileStream, not MemoryStream.
                // A private temporary file is deleted when closed, including failed loads.
                string path = Path.Combine(Application.temporaryCachePath, "silero-" + Guid.NewGuid().ToString("N") + ".tmp");
                using (var stream = new FileStream(path, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.None,
                    4096, FileOptions.DeleteOnClose))
                {
                    var bytes = asset.bytes;
                    stream.Write(bytes, 0, bytes.Length); stream.Position = 0;
                    _model = ModelLoader.Load(stream);
                }
            }
            finally { Resources.UnloadAsset(asset); }
            try
            {
                for (int i = 0; i < BatchCapacity; i++) _workers[i] = WorkerFactory.CreateWorker(BackendType.CPU, _model);
            }
            catch
            {
                foreach (var worker in _workers) worker?.Dispose();
                ReleaseConstants(); throw;
            }
        }

        public static async Task<SpeechActivitySession> CreatePreparedAsync(CancellationToken cancellation = default)
        {
            var session = new SpeechActivitySession(new SileroSpeechActivityBackend());
            try
            {
                // Compile/warm CPU kernels before the answer timer starts. Throwaway evidence is reset.
                session.Append(new float[512 * BatchCapacity]); session.CompleteInput();
                float started = Time.realtimeSinceStartup;
                while (!session.IsComplete)
                {
                    cancellation.ThrowIfCancellationRequested();
                    session.Tick();
                    var evidence = session.Snapshot();
                    if (evidence.Outcome == SpeechActivityResult.Error) throw new InvalidOperationException(evidence.Reason);
                    if (Time.realtimeSinceStartup - started > 15) throw new TimeoutException("Silero 발화 감지 준비 시간 초과");
                    if (!session.IsComplete) await Task.Yield();
                }
                session.Reset(); return session;
            }
            catch { session.Dispose(); throw; }
        }

        public void Schedule(float[] input576, float[] state256)
        {
            _singleInput[0] = input576;
            ScheduleBatch(_singleInput, _singleReset, 1, state256);
        }

        public void ScheduleBatch(float[][] inputs576, bool[] resetState, int count, float[] initialState256)
        {
            if (_disposed) throw new ObjectDisposedException(nameof(SileroSpeechActivityBackend));
            if (_pendingCount != 0) throw new InvalidOperationException("Silero step already pending");
            if (count < 1 || count > BatchCapacity) throw new ArgumentOutOfRangeException(nameof(count));
            try
            {
                _state = new TensorFloat(new TensorShape(2, 1, 128), initialState256);
                TensorFloat state = _state;
                _pendingCount = count;
                for (int i = 0; i < count; i++)
                {
                    if (resetState[i])
                    {
                        if (_zeroState == null) _zeroState = new TensorFloat(new TensorShape(2, 1, 128), new float[256]);
                        state = _zeroState;
                    }
                    _audio[i] = new TensorFloat(new TensorShape(1, 576), inputs576[i]);
                    _inputs["input"] = _audio[i]; _inputs["state"] = state;
                    // Different workers keep borrowed outputs alive throughout this small chain.
                    // Sentis CPU tensor fences carry recurrent dependencies; no readback between steps.
                    _workers[i].Execute(_inputs);
                    _probabilities[i] = _workers[i].PeekOutput("output") as TensorFloat;
                    state = _workers[i].PeekOutput("stateN") as TensorFloat;
                    if (_probabilities[i] == null || state == null) throw new InvalidOperationException("Invalid Silero outputs");
                }
                _nextState = state;
                global::Unity.Jobs.JobHandle.ScheduleBatchedJobs();
            }
            catch { ReleaseInputs(); throw; }
        }

        public bool TryComplete(out float probability, float[] nextState256)
        {
            probability = 0;
            if (_pendingCount > 1) throw new InvalidOperationException("Use TryCompleteBatch for a batch.");
            if (!TryCompleteBatch(_singleProbability, nextState256)) return false;
            probability = _singleProbability[0]; return true;
        }

        public bool TryCompleteBatch(float[] probabilities, float[] nextState256)
        {
            if (_pendingCount == 0) return false;
            // CPU AsyncReadbackRequest and FlushSchedule(false) both block in Sentis 1.2.
            // Only poll fences; MakeReadable is called after BOTH output jobs finish.
            if (!_nextState.IsAsyncReadbackRequestDone()) return false;
            for (int i = 0; i < _pendingCount; i++) if (!_probabilities[i].IsAsyncReadbackRequestDone()) return false;
            for (int i = 0; i < _pendingCount; i++)
            {
                _probabilities[i].MakeReadable(); probabilities[i] = _probabilities[i][0];
            }
            _nextState.MakeReadable();
            for (int i = 0; i < 256; i++) nextState256[i] = _nextState[i];
            ReleaseInputs(); return true;
        }
        void ReleaseInputs()
        {
            for (int i = 0; i < BatchCapacity; i++) { _audio[i]?.Dispose(); _audio[i] = null; _probabilities[i] = null; }
            _state?.Dispose(); _zeroState?.Dispose(); _state = _zeroState = _nextState = null;
            _inputs.Clear(); _pendingCount = 0;
        }
        void ReleaseConstants()
        {
            if (_model == null) return;
            var released = new HashSet<NativeTensorArray>();
            foreach (var c in _model.constants) if (c.weights != null && released.Add(c.weights)) c.weights.Dispose();
        }
        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            // Only teardown may complete a final small CPU job. Per-frame recognition never waits.
            for (int i = BatchCapacity - 1; i >= 0; i--) _workers[i]?.Dispose();
            ReleaseInputs(); ReleaseConstants();
        }
    }
}
