#if UNITY_EDITOR && UNITY_INCLUDE_TESTS
using System.Collections;
using System;
using System.Linq;
using NUnit.Framework;
using UnityEngine;
using UnityEngine.TestTools;
using DomiCube.PhonemeMatching.Unity;

namespace DomiCube.PhonemeMatching.Tests
{
    public sealed class InputDeadlineTests
    {
        static PronunciationListener Create(GameObject go,
            AsyncRecognitionSessionTests.DeferredRecognizer recognizer, float seconds)
        {
            var listener = go.AddComponent<PronunciationListener>();
            listener.SetRecognizer(recognizer);
            listener.ConfigureOrthographicWordPolicy();
            listener.LoadData(Resources.Load<TextAsset>("DomiCube/PhonemeMatching/MusicWebV4/ko_child_v2").text, null);
            listener.TargetWords = new[] { "사과" };
            listener.TimeoutSeconds = seconds;
            return listener;
        }

        [UnityTest]
        public IEnumerator PendingAnswerCanConfirmAfterTheInputDeadline()
        {
            var go = new GameObject("Input deadline regression");
            try
            {
                var recognizer = new AsyncRecognitionSessionTests.DeferredRecognizer();
                var listener = Create(go, recognizer, .55f);
                var buffer = new AudioWindowBuffer(2.5f, .5f);
                int timeouts = 0, confirmations = 0;
                listener.OnTimedOut.AddListener(() => timeouts++);
                listener.OnConfirmed.AddListener((_, __) => confirmations++);
                listener.ListenFrom(buffer);
                buffer.Append(AsyncRecognitionSessionTests.Speech(16000));
                float afterDeadline = Time.realtimeSinceStartup + .65f;
                while (Time.realtimeSinceStartup < afterDeadline) yield return null;
                Assert.That(timeouts, Is.Zero, "The input deadline must not discard pending inference.");
                Assert.That(listener.IsListening, Is.True);
                Assert.That(recognizer.LastToken.IsCancellationRequested, Is.False);
                float safetyLimit = Time.realtimeSinceStartup + 2;
                while (listener.IsListening && Time.realtimeSinceStartup < safetyLimit)
                {
                    if (recognizer.Pending != null) recognizer.Complete("사과");
                    yield return null;
                }
                Assert.That(confirmations, Is.EqualTo(1));
                Assert.That(timeouts, Is.Zero);
                Assert.That(listener.IsListening, Is.False);
            }
            finally { UnityEngine.Object.DestroyImmediate(go); }
        }

        static IEnumerator Until(Func<bool> condition)
        {
            float end = Time.realtimeSinceStartup + 3;
            while (!condition() && Time.realtimeSinceStartup < end) yield return null;
            Assert.That(condition(), Is.True, "Expected listener transition did not complete.");
        }

        [TestCase(160000, 2)]
        [TestCase(159999, 2)]
        [TestCase(160001, 2)]
        [TestCase(159999, 4)]
        public void ClosingPreservesTailClipsLateSpeechAndDoesNotDuplicateWindows(int capturedLimit, int confirmations)
        {
            var buffer = new AudioWindowBuffer(2.5f, .5f);
            buffer.SetInputSampleLimit(capturedLimit);
            buffer.Append(new float[capturedLimit - 1600]);
            buffer.Append(Enumerable.Repeat(.25f, 1600).Concat(Enumerable.Repeat(.9f, 16000)).ToArray());
            buffer.CompleteInput(confirmations - 1);
            long end = buffer.AppendedSamples;
            int frames = buffer.PendingFrames;
            buffer.CompleteInput(confirmations - 1);
            buffer.Append(Enumerable.Repeat(.9f, 16000).ToArray());
            Assert.That(buffer.CapturedSamples, Is.EqualTo(capturedLimit));
            Assert.That(buffer.AppendedSamples, Is.EqualTo(end));
            Assert.That(buffer.PendingFrames, Is.EqualTo(frames));
            Assert.That(buffer.IsInputComplete, Is.True);
            long previousEnd = 0;
            int voiced = 0;
            float[] last = null;
            while (buffer.TryReadFrame(out var frame))
            {
                Assert.That(frame.EndSampleIndex - previousEnd, Is.EqualTo(8000));
                Assert.That(frame.Window, Has.None.EqualTo(.9f), "Post-deadline speech leaked into inference.");
                if (frame.Window.Any(x => x == .25f)) voiced++;
                last = frame.Window; previousEnd = frame.EndSampleIndex;
            }
            Assert.That(voiced, Is.GreaterThanOrEqualTo(confirmations));
            Assert.That(last.Skip(last.Length - 8000), Is.All.Zero, "The final hop must be generated silence.");
            buffer.Reset();
            Assert.That(buffer.IsInputComplete, Is.False);
            buffer.Append(new float[8000]);
            Assert.That(buffer.CapturedSamples, Is.EqualTo(8000));
        }

        [Test]
        public void EmptyInputDoesNotGenerateEvidenceAndClosingKeepsOverflowVisible()
        {
            var empty = new AudioWindowBuffer(2.5f, .5f);
            empty.CompleteInput(1);
            Assert.That(empty.PendingFrames, Is.Zero);
            var overflow = new AudioWindowBuffer(2.5f, .5f, 1);
            overflow.Append(new float[8000]);
            overflow.CompleteInput(1);
            Assert.That(overflow.Overflowed, Is.True);
            Assert.Throws<InvalidOperationException>(() => overflow.TryReadFrame(out _));
        }

        [UnityTest]
        public IEnumerator DelayedCaptureTailIsIncludedButSamplesBeyondTheLimitAreRejected()
        {
            var go = new GameObject("Delayed device delivery");
            try
            {
                var recognizer = new AsyncRecognitionSessionTests.DeferredRecognizer();
                var listener = Create(go, recognizer, .125f);
                var buffer = new AudioWindowBuffer(2.5f, .5f);
                int timeouts = 0, confirmations = 0;
                listener.OnTimedOut.AddListener(() => timeouts++);
                listener.OnConfirmed.AddListener((_, __) => confirmations++);
                listener.ListenFrom(buffer);
                buffer.Append(new float[1600]);
                yield return Until(() => listener.IsFinalizing);
                Assert.That(buffer.IsInputComplete, Is.False);
                Assert.That(listener.IsAcceptingAudio, Is.False);
                Assert.That(timeouts, Is.Zero);
                // Only the first 400 of this late callback belong to the answer.
                buffer.Append(Enumerable.Repeat(.2f, 400).Concat(Enumerable.Repeat(.9f, 8000)).ToArray());
                Assert.That(buffer.CapturedSamples, Is.EqualTo(2000));
                Assert.That(buffer.Snapshot(), Has.None.EqualTo(.9f));
                yield return Until(() => !listener.IsListening);
                // <100ms of voiced audio is below the existing volume gate: no fabricated answer.
                Assert.That(confirmations, Is.Zero);
                Assert.That(timeouts, Is.EqualTo(1));
                Assert.That(recognizer.Calls, Is.Zero);
            }
            finally { UnityEngine.Object.DestroyImmediate(go); }
        }

        [UnityTest]
        public IEnumerator BoundaryDecodeCanFinishThenReceiveTwoIndependentConfirmations()
        {
            var go = new GameObject("Incomplete boundary decode");
            try
            {
                var recognizer = new AsyncRecognitionSessionTests.DeferredRecognizer();
                var listener = Create(go, recognizer, .125f);
                var buffer = new AudioWindowBuffer(2.5f, .5f);
                int timeouts = 0, confirmations = 0;
                listener.OnTimedOut.AddListener(() => timeouts++);
                listener.OnConfirmed.AddListener((_, __) => confirmations++);
                listener.ListenFrom(buffer); buffer.Append(AsyncRecognitionSessionTests.Speech(2000));
                foreach (string text in new[] { "사", "사과", "사과" })
                {
                    yield return Until(() => recognizer.Pending != null);
                    Assert.That(timeouts + confirmations, Is.Zero);
                    recognizer.Complete(text);
                    yield return null;
                }
                yield return Until(() => confirmations == 1);
                Assert.That(recognizer.Calls, Is.EqualTo(3));
                Assert.That(timeouts, Is.Zero);
            }
            finally { UnityEngine.Object.DestroyImmediate(go); }
        }

        [UnityTest]
        public IEnumerator MissingCaptureTailIsAnInputErrorInsteadOfAChildTimeout()
        {
            var go = new GameObject("Stalled device delivery");
            try
            {
                var recognizer = new AsyncRecognitionSessionTests.DeferredRecognizer();
                var listener = Create(go, recognizer, .125f);
                listener.FinalizationStallSeconds = .1f;
                var buffer = new AudioWindowBuffer(2.5f, .5f);
                int timeouts = 0;
                listener.OnTimedOut.AddListener(() => timeouts++);
                LogAssert.Expect(LogType.Error, "[PronunciationListener] 음성 판정 응답이 중단되었습니다. 입력 장치와 모델을 확인하세요.");
                listener.ListenFrom(buffer); buffer.Append(new float[800]);
                yield return Until(() => !listener.IsListening);
                Assert.That(timeouts, Is.Zero);
                Assert.That(recognizer.Calls, Is.Zero);
            }
            finally { UnityEngine.Object.DestroyImmediate(go); }
        }

        [UnityTest]
        public IEnumerator NonMatchingResultsDrainBeforeOneTimeout()
        {
            var go = new GameObject("Nonmatching input deadline");
            try
            {
                var recognizer = new AsyncRecognitionSessionTests.DeferredRecognizer();
                var listener = Create(go, recognizer, .125f);
                var buffer = new AudioWindowBuffer(2.5f, .5f);
                int closed = 0, timeouts = 0, frames = 0;
                listener.OnInputClosed.AddListener(() => closed++);
                listener.OnTimedOut.AddListener(() => timeouts++);
                listener.OnFrameScoredDetailed.AddListener(_ => frames++);
                listener.ListenFrom(buffer);
                buffer.Append(AsyncRecognitionSessionTests.Speech(2000));
                yield return Until(() => listener.IsFinalizing);
                Assert.That(listener.IsAcceptingAudio, Is.False);
                Assert.That(timeouts, Is.Zero);
                for (int i = 1; i <= 3; i++)
                {
                    yield return Until(() => recognizer.Pending != null);
                    Assert.That(timeouts, Is.Zero);
                    recognizer.Complete("바나나");
                    yield return Until(() => frames == i);
                }
                yield return Until(() => !listener.IsListening);
                yield return null;
                Assert.That(closed, Is.EqualTo(1));
                Assert.That(timeouts, Is.EqualTo(1));
                Assert.That(frames, Is.EqualTo(3));
            }
            finally { UnityEngine.Object.DestroyImmediate(go); }
        }

        [UnityTest]
        public IEnumerator FinalizationPauseRetainsAudioAndDefersResultsBeyondWatchdog()
        {
            var go = new GameObject("Paused finalization");
            try
            {
                var recognizer = new AsyncRecognitionSessionTests.DeferredRecognizer();
                var listener = Create(go, recognizer, .125f);
                listener.FinalizationStallSeconds = .1f;
                var buffer = new AudioWindowBuffer(2.5f, .5f);
                int confirmations = 0;
                listener.OnConfirmed.AddListener((_, __) => confirmations++);
                listener.ListenFrom(buffer);
                buffer.Append(AsyncRecognitionSessionTests.Speech(2000));
                yield return Until(() => recognizer.Pending != null);
                listener.SetFinalizationPaused(true);
                recognizer.Complete("사과");
                float end = Time.realtimeSinceStartup + .25f;
                while (Time.realtimeSinceStartup < end) yield return null;
                Assert.That(listener.IsFinalizing && listener.IsListening, Is.True);
                Assert.That(listener.LastFrameScored, Is.Null);
                Assert.That(confirmations, Is.Zero);
                listener.SetFinalizationPaused(false);
                yield return Until(() => recognizer.Pending != null);
                recognizer.Complete("사과");
                yield return Until(() => confirmations == 1);
            }
            finally { UnityEngine.Object.DestroyImmediate(go); }
        }

        [UnityTest]
        public IEnumerator StalledFinalizationIsAnInputErrorAndIgnoresLateCompletion()
        {
            var go = new GameObject("Finalization watchdog");
            try
            {
                var recognizer = new AsyncRecognitionSessionTests.DeferredRecognizer();
                var listener = Create(go, recognizer, .125f);
                listener.FinalizationStallSeconds = .1f;
                var buffer = new AudioWindowBuffer(2.5f, .5f);
                int timeouts = 0, confirmations = 0;
                listener.OnTimedOut.AddListener(() => timeouts++);
                listener.OnConfirmed.AddListener((_, __) => confirmations++);
                LogAssert.Expect(LogType.Error, "[PronunciationListener] 음성 판정 응답이 중단되었습니다. 입력 장치와 모델을 확인하세요.");
                listener.ListenFrom(buffer);
                buffer.Append(AsyncRecognitionSessionTests.Speech(2000));
                yield return Until(() => !listener.IsListening);
                Assert.That(recognizer.LastToken.IsCancellationRequested, Is.True);
                recognizer.Complete("사과");
                yield return null;
                Assert.That(timeouts + confirmations, Is.Zero);
            }
            finally { UnityEngine.Object.DestroyImmediate(go); }
        }

        [UnityTest]
        public IEnumerator NavigationFromInputClosedCancelsBeforeScoringAndCannotTimeoutTheNewQuestion()
        {
            var go = new GameObject("Navigation at input close");
            try
            {
                var recognizer = new AsyncRecognitionSessionTests.DeferredRecognizer();
                var listener = Create(go, recognizer, .125f);
                var oldBuffer = new AudioWindowBuffer(2.5f, .5f);
                var newBuffer = new AudioWindowBuffer(2.5f, .5f);
                int closed = 0, timeouts = 0;
                listener.OnTimedOut.AddListener(() => timeouts++);
                listener.OnInputClosed.AddListener(() => {
                    closed++;
                    listener.TimeoutSeconds = 10;
                    listener.ListenFrom(newBuffer);
                });
                listener.ListenFrom(oldBuffer);
                oldBuffer.Append(AsyncRecognitionSessionTests.Speech(2000));
                yield return Until(() => closed == 1);
                yield return null;
                Assert.That(listener.IsListening, Is.True);
                Assert.That(listener.IsFinalizing, Is.False);
                Assert.That(recognizer.Calls, Is.Zero);
                Assert.That(timeouts, Is.Zero);
                Assert.That(newBuffer.CapturedSamples, Is.Zero);
            }
            finally { UnityEngine.Object.DestroyImmediate(go); }
        }
    }
}
#endif
