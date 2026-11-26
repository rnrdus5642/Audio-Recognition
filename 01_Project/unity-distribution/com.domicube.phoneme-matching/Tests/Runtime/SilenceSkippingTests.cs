using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Newtonsoft.Json.Linq;
using NUnit.Framework;

namespace DomiCube.PhonemeMatching.Tests
{
    public sealed class SilenceSkippingTests
    {
        private class CountingRecognizer : IPhonemeRecognizer
        {
            public string Language => "ko";
            public int Calls;
            public List<string> Recognize(float[] audio)
                => Korean.JamoIpa.ToPhonemes(Korean.Rules.Apply("사과"));
            public virtual void RecognizeWithText(float[] audio, out string text, out List<string> phonemes)
            { Calls++; text = "사과"; phonemes = Recognize(audio); }
        }

        private sealed class AsyncCountingRecognizer : CountingRecognizer, IAsyncPhonemeRecognizer
        {
            public bool IsRecognizing => false;
            public Task<RecognitionResult> RecognizeAsync(float[] audio, CancellationToken cancellation)
            { Calls++; return Task.FromResult(new RecognitionResult("사과", Recognize(audio))); }
            public override void RecognizeWithText(float[] audio, out string text, out List<string> phonemes)
                => throw new InvalidOperationException("Async session called synchronous inference.");
        }

        private static ConfusionMatrix Matrix()
        {
#if UNITY_5_3_OR_NEWER
            return PhonemeData.LoadMatrix(UnityEngine.Resources.Load<UnityEngine.TextAsset>(
                "DomiCube/PhonemeMatching/MusicWebV4/ko_child_v2").text);
#else
            return PhonemeData.LoadMatrix(RepoFiles.Read("shared/confusion_matrices/ko_child_v2.json"));
#endif
        }

        private static PronunciationSession Session(IPhonemeRecognizer recognizer, AudioWindowBuffer buffer = null)
        {
            var session = PronunciationSession.ForOrthographicWord(Matrix(), recognizer, buffer: buffer);
            session.Begin("사과");
            return session;
        }

        private static float[] Window(float level = 0, int chunks = 125)
        {
            var pcm = new float[40000];
            for (int i = 0; i < chunks * 320; i++) pcm[i] = level;
            return pcm;
        }

        [TestCase(0f, 125, true)]
        [TestCase(.0059f, 125, true)]
        [TestCase(.006f, 4, true)]
        [TestCase(.006f, 5, false)]
        [TestCase(.006f, 125, false)]
        public void DirectPushUsesTheExistingVoiceThreshold(float level, int chunks, bool skip)
        {
            var recognizer = new CountingRecognizer();
            var session = Session(recognizer);
            var pcm = Window(level, chunks);
            var original = (float[])pcm.Clone();
            var frame = session.Push(pcm, .5);
            Assert.That(recognizer.Calls, Is.EqualTo(skip ? 0 : 1));
            Assert.That(frame.InferenceSkipped, Is.EqualTo(skip));
            Assert.That(frame.Text, Is.EqualTo(skip ? "" : "사과"));
            Assert.That(frame.WordDecision.Passed, Is.EqualTo(!skip));
            Assert.That(frame.Confirmed, Is.False);
            Assert.That(frame.WordDecision.ElapsedSeconds, Is.EqualTo(.5));
            Assert.That(frame.AudioPeak, Is.EqualTo((double)level));
            Assert.That(frame.AudioRms, Is.EqualTo(Math.Abs(level) * Math.Sqrt(chunks / 125.0)).Within(1e-8));
            Assert.That(pcm, Is.EqualTo(original), "Capture PCM must not be changed.");
            if (skip)
            {
                Assert.That(frame.Phonemes, Is.Empty);
                Assert.That(frame.Streak, Is.Zero);
                Assert.That(frame.DecisionReason, Is.EqualTo("no_voice"));
            }
        }

        [TestCase(false)]
        [TestCase(true)]
        public void TenSecondsOfSilenceStillProducesTwentyTimedFramesAndSpeechConfirmsNormally(bool async)
        {
            CountingRecognizer recognizer = async ? new AsyncCountingRecognizer() : new CountingRecognizer();
            var buffer = new AudioWindowBuffer(2.5f, .5f);
            var session = Session(recognizer, buffer);
            for (int i = 1; i <= 20; i++)
            {
                buffer.Append(new float[8000]);
                Assert.That(session.TryAdvance(out var frame), Is.True);
                Assert.That(frame.InferenceSkipped, Is.True);
                Assert.That(frame.EndSampleIndex, Is.EqualTo(i * 8000));
                Assert.That(frame.WordDecision.ElapsedSeconds, Is.EqualTo(i * .5));
                Assert.That(frame.WordDecision.Frames, Is.EqualTo(i));
                Assert.That(frame.Confirmed, Is.False);
                Assert.That(session.IsRecognitionPending, Is.False);
                Assert.That(session.TryAdvance(out _), Is.False, "No duplicate frame without new PCM.");
            }
            Assert.That(recognizer.Calls, Is.Zero);
            Assert.That(session.IsActive, Is.True);
            Assert.That(buffer.AppendedSamples, Is.EqualTo(160000));
            for (int i = 1; i <= 2; i++)
            {
                buffer.Append(Enumerable.Repeat(.1f, 8000).ToArray());
                Assert.That(session.TryAdvance(out var frame), Is.True);
                Assert.That(frame.InferenceSkipped, Is.False);
                Assert.That(frame.EndSampleIndex, Is.EqualTo(160000 + i * 8000));
                Assert.That(frame.WordDecision.ElapsedSeconds, Is.EqualTo(10 + i * .5));
                Assert.That(frame.Streak, Is.EqualTo(i));
                Assert.That(frame.Confirmed, Is.EqualTo(i == 2));
            }
            Assert.That(recognizer.Calls, Is.EqualTo(2));
        }

        [TestCase(false)]
        [TestCase(true)]
        public void RollingWindowRetainsSpeechUntilItLeavesTheContext(bool async)
        {
            CountingRecognizer recognizer = async ? new AsyncCountingRecognizer() : new CountingRecognizer();
            var buffer = new AudioWindowBuffer(2.5f, .5f);
            var session = Session(recognizer, buffer);
            // Ask for another word so the session keeps running through the tail.
            session.Begin("포도");
            buffer.Append(Enumerable.Repeat(.1f, 8000).ToArray());
            for (int i = 0; i <= 5; i++)
            {
                if (i > 0) buffer.Append(new float[8000]);
                Assert.That(session.TryAdvance(out var frame), Is.True);
                Assert.That(frame.InferenceSkipped, Is.EqualTo(i == 5));
            }
            Assert.That(recognizer.Calls, Is.EqualTo(5));
        }

        [TestCase(false)]
        [TestCase(true)]
        public void AsyncThresholdAndPartialHopUseTheWholePaddedWindow(bool atThreshold)
        {
            var recognizer = new AsyncCountingRecognizer();
            var buffer = new AudioWindowBuffer(2.5f, .5f);
            var session = Session(recognizer, buffer);
            var hop = Window(.006f, atThreshold ? 5 : 4).Take(8000).ToArray();
            buffer.Append(hop.Take(7999).ToArray());
            Assert.That(session.TryAdvance(out _), Is.False);
            Assert.That(recognizer.Calls, Is.Zero);
            buffer.Append(new[] { hop[7999] });
            Assert.That(session.TryAdvance(out var frame), Is.True);
            Assert.That(frame.InferenceSkipped, Is.EqualTo(!atThreshold));
            Assert.That(recognizer.Calls, Is.EqualTo(atThreshold ? 1 : 0));
            Assert.That(frame.WordDecision.VoiceFraction, Is.EqualTo((atThreshold ? 5 : 4) / 125.0));
        }

        [TestCase(float.NaN)]
        [TestCase(float.PositiveInfinity)]
        [TestCase(1.1f)]
        public void QuietWindowStillValidatesEverySampleBeforeSkipping(float invalid)
        {
            var recognizer = new CountingRecognizer();
            var session = Session(recognizer);
            var pcm = Window(); pcm[39999] = invalid;
            Assert.Throws<ArgumentException>(() => session.Push(pcm));
            Assert.That(recognizer.Calls, Is.Zero);
            Assert.That(session.LastFrame, Is.Null);
        }

        [Test]
        public void SilenceCannotConfirmAndOldEvidenceExpires()
        {
            var recognizer = new CountingRecognizer();
            var session = Session(recognizer);
            Assert.That(session.Push(Window(.1f)).Streak, Is.EqualTo(1));
            var gap = session.Push(Window());
            Assert.That(gap.InferenceSkipped, Is.True);
            Assert.That(gap.Streak, Is.EqualTo(1));
            Assert.That(gap.WordDecision.ConfirmationWaiting, Is.True);
            Assert.That(gap.Confirmed, Is.False);
            Assert.That(session.Push(Window()).Streak, Is.Zero);
            Assert.That(session.LastConfirmation, Is.Null);
            Assert.That(session.Push(Window(.1f)).Confirmed, Is.False);
            Assert.That(session.Push(Window(.1f)).Confirmed, Is.True);
            Assert.That(recognizer.Calls, Is.EqualTo(3));
        }

        [Test]
        public void OneSilentGapRetainsTheExistingUncertainFrameAllowance()
        {
            var recognizer = new CountingRecognizer();
            var session = Session(recognizer);
            session.Push(Window(.1f), .5);
            var gap = session.Push(Window(), 1);
            Assert.That(gap.Text, Is.Empty);
            Assert.That(gap.Confirmed, Is.False);
            Assert.That(session.Push(Window(.1f), 1.5).Confirmed, Is.True);
            Assert.That(recognizer.Calls, Is.EqualTo(2));
            session.Begin("사과");
            session.Push(Window(.1f), .5);
            Assert.That(session.Push(Window(), 2).Streak, Is.Zero, "Wall gaps must still expire evidence.");
            Assert.That(session.Push(Window(.1f), 2.5).Confirmed, Is.False);
        }

        [Test]
        public void CancelledInferenceCannotLeakIntoTheNextSilentQuestion()
        {
            var recognizer = new AsyncRecognitionSessionTests.DeferredRecognizer();
            var buffer = new AudioWindowBuffer(2.5f, .5f);
            var session = Session(recognizer, buffer);
            buffer.Append(Enumerable.Repeat(.1f, 8000).ToArray());
            Assert.That(session.TryAdvance(out _), Is.False);
            session.End(); session.Begin("사과"); buffer.Append(new float[8000]);
            Assert.That(recognizer.LastToken.IsCancellationRequested, Is.True);
            Assert.That(session.TryAdvance(out _), Is.False);
            Assert.That(buffer.PendingFrames, Is.EqualTo(1));
            recognizer.Complete("사과");
            Assert.That(session.TryAdvance(out var frame), Is.True);
            Assert.That(frame.InferenceSkipped, Is.True);
            Assert.That(frame.Text, Is.Empty);
            Assert.That(frame.Streak, Is.Zero);
            Assert.That(frame.EndSampleIndex, Is.EqualTo(8000));
            Assert.That(session.IsRecognitionPending, Is.False);
            Assert.That(recognizer.Calls, Is.EqualTo(1));
        }

        [Test]
        public void SkipDiagnosticsAreExplicitAndLegacySessionsStillRunInference()
        {
            var recognizer = new CountingRecognizer();
            var session = Session(recognizer);
            var skipped = session.Push(Window());
            var json = JObject.Parse(RecognitionDiagnostics.ToJson(new[] { "사과" }, new[] { skipped }));
            Assert.That((bool)json["frames"][0]["inference_skipped"], Is.True);
            Assert.That((string)json["frames"][0]["recognized_text"], Is.Empty);
            var catalog = new TargetCatalog { Answers = new List<Answer> {
                new Answer { Id = "apple", Text = "사과", Threshold = .85,
                    Phonemes = recognizer.Recognize(null) } } };
            var legacy = new PronunciationSession(Matrix(), catalog, recognizer);
            legacy.Begin("사과");
            Assert.That(legacy.Push(Window()).InferenceSkipped, Is.False);
            Assert.That(recognizer.Calls, Is.EqualTo(1));
        }
    }
}
