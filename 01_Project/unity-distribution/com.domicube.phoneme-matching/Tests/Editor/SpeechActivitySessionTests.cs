using System;
using System.Collections.Generic;
using NUnit.Framework;

namespace DomiCube.PhonemeMatching.Tests
{
    public sealed class SpeechActivitySessionTests
    {
        sealed class BatchBackend : IBatchedSpeechActivityBackend
        {
            public int MaximumBatchSize => 4;
            public bool Ready = true;
            public int Count, Batches;
            public float Probability = .01f;
            public readonly List<float[]> Inputs = new List<float[]>();
            public readonly List<bool> Resets = new List<bool>();
            public void Schedule(float[] input, float[] state) => throw new InvalidOperationException();
            public bool TryComplete(out float probability, float[] state) => throw new InvalidOperationException();
            public void ScheduleBatch(float[][] inputs, bool[] resets, int count, float[] state)
            {
                Assert.AreEqual(0, Count); Count = count; Batches++;
                Assert.LessOrEqual(count, 4);
                for (int i = 0; i < count; i++) { Inputs.Add((float[])inputs[i].Clone()); Resets.Add(resets[i]); }
            }
            public bool TryCompleteBatch(float[] probabilities, float[] state)
            {
                if (!Ready) return false;
                for (int i = 0; i < Count; i++) probabilities[i] = Probability;
                Count = 0; return true;
            }
            public void Dispose() { }
        }

        [Test] public void BatchedBackendKeepsUpWithTenSecondsAtFifteenTicksPerSecond()
        {
            var backend = new BatchBackend();
            using (var session = new SpeechActivitySession(backend))
            {
                int sent = 0;
                for (int frame = 1; frame <= 150; frame++)
                {
                    int due = frame * 160000 / 150;
                    session.Append(new float[due - sent]); sent = due;
                    if (frame == 150) session.CompleteInput();
                    session.Tick();
                }
                session.Tick();
                Assert.IsTrue(session.IsComplete); Assert.AreEqual(160000, session.ProcessedSamples);
                Assert.AreEqual("no_response", session.Snapshot().Outcome);
            }
        }
        [Test] public void PauseInsideBatchKeepsEvidenceButSeparatesContextsAndSpeechRuns()
        {
            var backend = new BatchBackend { Probability = .9f };
            using (var session = new SpeechActivitySession(backend))
            {
                var part = new float[1024]; for (int i = 0; i < part.Length; i++) part[i] = .2f;
                session.Append(part); session.EndSegment(); session.Append(part); session.CompleteInput(); Drain(session);
                Assert.AreEqual(1, backend.Batches); CollectionAssert.AreEqual(new[] { true, false, true, false }, backend.Resets);
                Assert.AreEqual(0, backend.Inputs[2][0]); Assert.AreEqual(.2f, backend.Inputs[3][0]);
                Assert.AreEqual(2048, session.Snapshot().SpeechSamples);
                Assert.AreEqual(1024, session.Snapshot().LongestSpeechSamples);
                Assert.AreEqual("uncertain", session.Snapshot().Outcome);
            }
        }
        [Test] public void CancelDropsAnEntirePendingBatchWithoutReusingItsInputBuffers()
        {
            var backend = new BatchBackend { Ready = false, Probability = .9f };
            using (var session = new SpeechActivitySession(backend))
            {
                session.Append(new float[2048]); session.Tick(); session.Reset();
                session.Append(new float[512]); session.CompleteInput(); session.Tick();
                Assert.AreEqual(1, backend.Batches); backend.Ready = true; session.Tick();
                Assert.AreEqual(0, session.ProcessedSamples); backend.Probability = .01f; session.Tick();
                Assert.AreEqual("no_response", session.Snapshot().Outcome); Assert.AreEqual(512, session.ProcessedSamples);
                Assert.IsTrue(backend.Resets[4]);
            }
        }
        [Test] public void BatchSchedulingIsBoundedAndNeverWaitsForAnUnfinishedJob()
        {
            var backend = new BatchBackend { Ready = false };
            using (var session = new SpeechActivitySession(backend))
            {
                session.Append(new float[160000]); session.CompleteInput();
                for (int i = 0; i < 100; i++) session.Tick();
                Assert.AreEqual(1, backend.Batches); Assert.AreEqual(4, backend.Count);
                Assert.AreEqual(0, session.ProcessedSamples); Assert.AreEqual("pending", session.Snapshot().Outcome);
            }
        }
        sealed class Backend : ISpeechActivityBackend
        {
            public readonly Queue<float> Probabilities = new Queue<float>();
            public readonly List<float[]> Inputs = new List<float[]>();
            public readonly List<float[]> States = new List<float[]>();
            public bool Ready = true;
            public int Scheduled;
            bool pending;
            public void Schedule(float[] input, float[] state)
            {
                Assert.IsFalse(pending); pending = true; Scheduled++;
                Inputs.Add((float[])input.Clone()); States.Add((float[])state.Clone());
            }
            public bool TryComplete(out float probability, float[] state)
            {
                probability = 0;
                if (!Ready || !pending) return false;
                pending = false; probability = Probabilities.Count == 0 ? .01f : Probabilities.Dequeue();
                for (int i = 0; i < state.Length; i++) state[i] = 42;
                return true;
            }
            public void Dispose() { }
        }
        static void Drain(SpeechActivitySession session)
        {
            for (int i = 0; i < 5000 && session.HasPendingWork; i++) session.Tick();
            Assert.IsFalse(session.HasPendingWork);
        }
        [Test] public void TenSecondsOfSilenceIsNoResponseOnlyAfterDrain()
        {
            var backend = new Backend();
            using (var session = new SpeechActivitySession(backend))
            {
                session.Append(new float[160000]);
                Assert.AreEqual("pending", session.Snapshot().Outcome);
                session.CompleteInput();
                Assert.AreEqual("pending", session.Snapshot().Outcome);
                Drain(session);
                Assert.AreEqual("no_response", session.Snapshot().Outcome);
                Assert.AreEqual(160000, session.ProcessedSamples);
                Assert.AreEqual(313, backend.Scheduled);
            }
        }
        [Test] public void SpeechAtBeginningSurvivesNineSecondsOfSilence()
        {
            var backend = new Backend();
            for (int i = 0; i < 4; i++) backend.Probabilities.Enqueue(.9f);
            using (var session = new SpeechActivitySession(backend))
            {
                session.Append(new float[160000]); session.CompleteInput(); Drain(session);
                Assert.AreEqual("incorrect", session.Snapshot().Outcome);
                Assert.AreEqual(2048, session.Snapshot().SpeechSamples);
            }
        }
        [Test] public void ShortSyllableUsesHysteresisButSingleSpikeIsUncertain()
        {
            var backend = new Backend();
            backend.Probabilities.Enqueue(.8f); backend.Probabilities.Enqueue(.4f); backend.Probabilities.Enqueue(.4f);
            using (var session = new SpeechActivitySession(backend))
            {
                session.Append(new float[1536]); session.CompleteInput(); Drain(session);
                Assert.AreEqual("incorrect", session.Snapshot().Outcome);
                session.Reset(); backend.Probabilities.Enqueue(.8f);
                session.Append(new float[512]); session.CompleteInput(); Drain(session);
                Assert.AreEqual("uncertain", session.Snapshot().Outcome);
            }
        }
        [Test] public void PausePreservesEvidenceButResetsContextAndCannotJoinTinyFragments()
        {
            var backend = new Backend();
            for (int i = 0; i < 4; i++) backend.Probabilities.Enqueue(.9f);
            using (var session = new SpeechActivitySession(backend))
            {
                var part = new float[1024]; for (int i = 0; i < part.Length; i++) part[i] = .1f;
                session.Append(part); session.EndSegment(); session.Append(part); session.CompleteInput(); Drain(session);
                Assert.AreEqual("uncertain", session.Snapshot().Outcome);
                Assert.AreEqual(2048, session.Snapshot().SpeechSamples);
                Assert.AreEqual(1024, session.Snapshot().LongestSpeechSamples);
                Assert.AreEqual(.1f, backend.Inputs[1][0]);
                Assert.AreEqual(42, backend.States[1][0]);
                Assert.AreEqual(0, backend.Inputs[2][0]);
                Assert.AreEqual(0, backend.States[2][0]);
            }
        }
        [Test] public void CancelAndNextQuestionDiscardLateOldSpeech()
        {
            var backend = new Backend { Ready = false };
            backend.Probabilities.Enqueue(.99f); backend.Probabilities.Enqueue(.01f);
            using (var session = new SpeechActivitySession(backend))
            {
                session.Append(new float[512]); session.Tick(); session.Reset();
                session.Append(new float[512]); session.CompleteInput(); session.Tick();
                Assert.AreEqual(1, backend.Scheduled);
                backend.Ready = true; Drain(session);
                Assert.AreEqual("no_response", session.Snapshot().Outcome);
                Assert.AreEqual(512, session.ProcessedSamples);
                Assert.AreEqual(0, backend.States[1][0]);
            }
        }
        [Test] public void InFlightJobNeverBlocksOrCompletesPrematurely()
        {
            var backend = new Backend { Ready = false };
            using (var session = new SpeechActivitySession(backend))
            {
                session.Append(new float[1024]); session.CompleteInput();
                for (int i = 0; i < 10; i++) session.Tick();
                Assert.AreEqual(1, backend.Scheduled); Assert.IsFalse(session.IsComplete);
                Assert.AreEqual("pending", session.Snapshot().Outcome);
            }
        }
        [Test] public void PaddedTailCountsRealSamplesOnly()
        {
            var backend = new Backend(); backend.Probabilities.Enqueue(.99f);
            using (var session = new SpeechActivitySession(backend))
            {
                session.Append(new float[1]); session.CompleteInput(); Drain(session);
                Assert.AreEqual(1, session.Snapshot().SpeechSamples);
                Assert.AreEqual("uncertain", session.Snapshot().Outcome);
            }
        }
        [Test] public void MissingAudioAndInvalidProbabilityAreErrorsNotNoResponse()
        {
            var backend = new Backend();
            using (var session = new SpeechActivitySession(backend))
            {
                session.CompleteInput(); Assert.AreEqual("error", session.Snapshot().Outcome);
                session.Reset(); backend.Probabilities.Enqueue(float.NaN);
                session.Append(new float[512]); session.CompleteInput(); Drain(session);
                Assert.AreEqual("error", session.Snapshot().Outcome);
            }
        }
        [Test] public void CorruptOrIncompleteCaptureCannotBecomeNoResponse()
        {
            using (var session = new SpeechActivitySession(new Backend()))
            {
                session.Append(new[] { float.NaN }); session.CompleteInput();
                Assert.AreEqual("error", session.Snapshot().Outcome);
                session.Reset(); session.Append(new float[512]); session.Fail("capture_gap"); session.CompleteInput();
                Assert.AreEqual("error", session.Snapshot().Outcome);
            }
        }
        [Test] public void ClippingRequiresReviewEvenWithLowVadScore()
        {
            using (var session = new SpeechActivitySession(new Backend()))
            {
                var pcm = new float[512]; for (int i = 0; i < pcm.Length; i++) pcm[i] = 1;
                session.Append(pcm); session.CompleteInput(); Drain(session);
                Assert.AreEqual("uncertain", session.Snapshot().Outcome);
                Assert.AreEqual("excessive_clipping", session.Snapshot().Reason);
            }
        }
        [Test] public void QueueIsBoundedAndFailureDoesNotCreateChildJudgment()
        {
            using (var session = new SpeechActivitySession(new Backend(), new SpeechActivitySettings(maximumSamples: 512)))
            {
                session.Append(new float[513]); session.CompleteInput();
                Assert.AreEqual("error", session.Snapshot().Outcome); Assert.AreEqual(0, session.ReceivedSamples);
            }
        }
    }
}
