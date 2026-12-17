using System;
using System.IO;
using System.Security.Cryptography;
using System.Threading;
using System.Threading.Tasks;
using Newtonsoft.Json;
using NUnit.Framework;

namespace DomiCube.PhonemeMatching.Tests
{
    public sealed class SpeechModelLibraryTests
    {
        string directory;
        [SetUp] public void SetUp()
        {
            directory = Path.Combine(Path.GetTempPath(), "AudioAnswerModelTests", Guid.NewGuid().ToString("N"));
        }
        [TearDown] public void TearDown()
        {
            // This test owns a newly generated child directory and never touches the shared model library.
            string root = Path.GetFullPath(Path.Combine(Path.GetTempPath(), "AudioAnswerModelTests")) + Path.DirectorySeparatorChar;
            Assert.That(Path.GetFullPath(directory).StartsWith(root, StringComparison.OrdinalIgnoreCase));
            if (Directory.Exists(directory)) Directory.Delete(directory, true);
        }
        [Test] public void BundledReleaseAcceptsThePublishedLegacyManifest()
        {
            var release = SpeechModelRelease.Bundled;
            release.Compatibility = null; release.VocabularySha256 = null;
            Assert.DoesNotThrow(release.Validate);
        }
        [TestCase("filename")]
        [TestCase("part")]
        [TestCase("repository")]
        [TestCase("contract")]
        [TestCase("vocabulary")]
        [TestCase("size")]
        public void UnsafeOrIncompatibleReleaseIsRejected(string change)
        {
            var release = FutureRelease();
            switch (change)
            {
                case "filename": release.File = "../outside.sentis"; break;
                case "part": release.Parts[0].Name = "../outside.sentis.part1"; break;
                case "repository": release.Repository = "other/repo"; break;
                case "contract": release.Compatibility = "different-input-shape"; break;
                case "vocabulary": release.VocabularySha256 = new string('0', 64); break;
                case "size": release.Bytes++; break;
            }
            Assert.Throws<InvalidDataException>(release.Validate);
        }
        [Test] public void CheckingAnEmptyLibraryDoesNotInstallOrCreateFiles()
        {
            var result = new SpeechModelLibrary(directory).CheckLocal();
            Assert.That(result.Ready, Is.False);
            Assert.That(result.Available.Revision, Is.EqualTo(4));
            Assert.That(Directory.Exists(directory), Is.False);
        }
        [Test] public void CachedVerifiedCompatibleReleaseWorksOffline()
        {
            var release = FutureRelease();
            WriteInstalled(release);
            WriteSelection(release);
            var result = new SpeechModelLibrary(directory).CheckLocal();
            Assert.That(result.Ready, Is.True);
            Assert.That(result.Installed.Revision, Is.EqualTo(5));
            Assert.That(result.HasUpdate, Is.False);
        }
        [Test] public void AModifiedModelIsNotReportedReady()
        {
            var release = FutureRelease();
            WriteInstalled(release); WriteSelection(release);
            File.SetLastWriteTimeUtc(release.PathIn(directory), DateTime.UtcNow.AddMinutes(10));
            Assert.That(new SpeechModelLibrary(directory).CheckLocal().Ready, Is.False);
        }
        [Test] public void CorruptSelectionFallsBackWithoutThrowing()
        {
            Directory.CreateDirectory(directory);
            File.WriteAllText(Path.Combine(directory, "selected-ko-jamo-sentis1.json"), "{broken");
            Assert.That(new SpeechModelLibrary(directory).CheckLocal().Ready, Is.False);
        }
        [Test] public void ExplicitInstallationOfVerifiedFileDoesNotNeedNetwork()
        {
            var release = FutureRelease(); WriteInstalled(release);
            new SpeechModelLibrary(directory).InstallAsync(release, null, CancellationToken.None).GetAwaiter().GetResult();
            Assert.That(new SpeechModelLibrary(directory).CheckLocal().Installed.Revision, Is.EqualTo(5));
        }
        [Test] public void CancelledInstallationPreservesTheSelectedModel()
        {
            var original = FutureRelease(); WriteInstalled(original); WriteSelection(original);
            var replacement = FutureRelease(); replacement.Tag = "model-v6-fixture";
            replacement.File = "fixture_v6.sentis"; replacement.Parts[0].Name = replacement.File + ".part1";
            WriteInstalled(replacement);
            using (var source = new CancellationTokenSource())
            {
                source.Cancel();
                Assert.Throws<OperationCanceledException>(() =>
                    new SpeechModelLibrary(directory).InstallAsync(replacement, null, source.Token).GetAwaiter().GetResult());
            }
            Assert.That(new SpeechModelLibrary(directory).CheckLocal().Installed.Revision, Is.EqualTo(5));
        }
        static SpeechModelRelease FutureRelease()
        {
            var release = SpeechModelRelease.Bundled;
            release.Tag = "model-v5-fixture"; release.File = "fixture_v5.sentis"; release.Bytes = 3;
            using (var hash = SHA256.Create()) release.Sha256 = BitConverter.ToString(hash.ComputeHash(new byte[] { 1, 2, 3 })).Replace("-", "").ToLowerInvariant();
            release.Parts = new[] { new SpeechModelRelease.Part { Name = release.File + ".part1", Bytes = 3 } };
            return release;
        }
        void WriteInstalled(SpeechModelRelease release)
        {
            Directory.CreateDirectory(directory);
            string path = release.PathIn(directory); File.WriteAllBytes(path, new byte[] { 1, 2, 3 });
            SharedSpeechModel.WriteVerificationReceipt(path, release.Bytes, release.Sha256, File.GetLastWriteTimeUtc(path).Ticks);
        }
        void WriteSelection(SpeechModelRelease release) => File.WriteAllText(Path.Combine(directory, "selected-ko-jamo-sentis1.json"), JsonConvert.SerializeObject(release));
    }
}
