using System;
using System.IO;
using System.Linq;
using System.Net.Http;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace DomiCube.PhonemeMatching
{
    /// <summary>Checking never downloads weights. Installation is an explicit caller action.</summary>
    public sealed class SpeechModelLibrary
    {
        public sealed class Status
        {
            public SpeechModelRelease Installed;
            public SpeechModelRelease Available;
            public string UpdateCheckMessage = "";
            public bool UpdateCheckSucceeded;
            public bool Ready => Installed != null;
            public bool HasUpdate => Ready && Available.Revision > Installed.Revision;
            public bool NeedsVerification;
        }
        readonly string _directory;
        public SpeechModelLibrary(string directory) { _directory = directory; }
        string SelectionPath => Path.Combine(_directory, "selected-ko-jamo-sentis1.json");
        public Status CheckLocal()
        {
            var expected = SpeechModelRelease.Bundled;
            var selected = ReadSelected();
            var result = new Status { Available = expected };
            if (selected != null && selected.Revision >= expected.Revision && IsInstalled(selected))
            { result.Installed = selected; result.Available = selected; }
            else if (IsInstalled(expected)) result.Installed = expected;
            result.NeedsVerification = !result.Ready && System.IO.File.Exists(expected.PathIn(_directory));
            return result;
        }
        bool IsInstalled(SpeechModelRelease release) => SharedSpeechModel.HasVerificationReceipt(
            release.PathIn(_directory), release.Bytes, release.Sha256);
        SpeechModelRelease ReadSelected()
        {
            try
            {
                if (!System.IO.File.Exists(SelectionPath) || new FileInfo(SelectionPath).Length > 32768) return null;
                var value = JsonConvert.DeserializeObject<SpeechModelRelease>(System.IO.File.ReadAllText(SelectionPath));
                value?.Validate();
                return value;
            }
            catch (IOException) { return null; }
            catch (UnauthorizedAccessException) { return null; }
            catch (JsonException) { return null; }
        }
        public async Task<Status> CheckUpdatesAsync(CancellationToken cancel)
        {
            var result = CheckLocal();
            try
            {
                using (var http = new HttpClient { Timeout = TimeSpan.FromSeconds(12), MaxResponseContentBufferSize = 1048576 })
                {
                    http.DefaultRequestHeaders.UserAgent.ParseAdd("AudioAnswer-Models/0.9.4");
                    var releases = JArray.Parse(await ReadJson(http,
                        "https://api.github.com/repos/" + SpeechModelRelease.RepositoryName + "/releases?per_page=30", cancel).ConfigureAwait(false));
                    foreach (var item in releases.OrderByDescending(x => Revision((string)x["tag_name"])))
                    {
                        if ((bool?)item["draft"] == true || (bool?)item["prerelease"] == true) continue;
                        string tag = (string)item["tag_name"];
                        if (Revision(tag) < result.Available.Revision) continue;
                        var asset = (item["assets"] as JArray)?.FirstOrDefault(a => (string)a["name"] == "model-manifest.json");
                        string url = (string)asset?["browser_download_url"];
                        if (url != "https://github.com/" + SpeechModelRelease.RepositoryName + "/releases/download/" + tag + "/model-manifest.json") continue;
                        SpeechModelRelease candidate;
                        try
                        {
                            candidate = JsonConvert.DeserializeObject<SpeechModelRelease>(await ReadJson(http, url, cancel).ConfigureAwait(false));
                            if (candidate == null || candidate.Tag != tag) continue;
                            candidate.Validate();
                        }
                        catch (InvalidDataException) { continue; }
                        catch (JsonException) { continue; }
                        // Immutable filenames preserve the installed version during failed/cancelled updates.
                        if (candidate.Revision > result.Available.Revision && candidate.File != result.Available.File)
                            result.Available = candidate;
                        break;
                    }
                    result.UpdateCheckSucceeded = true;
                    result.UpdateCheckMessage = result.HasUpdate ? "호환되는 새 모델이 있습니다." : "호환 모델 최신 버전 확인 완료";
                }
            }
            catch (Exception e) when (!(e is OperationCanceledException && cancel.IsCancellationRequested))
            { result.UpdateCheckMessage = "업데이트 확인 불가 · 인터넷 연결 후 다시 확인하세요."; }
            return result;
        }
        static int Revision(string tag) => new SpeechModelRelease { Tag = tag }.Revision;
        static async Task<string> ReadJson(HttpClient http, string url, CancellationToken cancel)
        {
            using (var response = await http.GetAsync(url, cancel).ConfigureAwait(false))
            {
                response.EnsureSuccessStatusCode();
                return await response.Content.ReadAsStringAsync().ConfigureAwait(false);
            }
        }
        public async Task InstallAsync(SpeechModelRelease release, Action<string, float> progress, CancellationToken cancel)
        {
            release.Validate();
            await SharedModelInstaller.EnsureAsync(release.PathIn(_directory), release.Bytes, release.Sha256,
                null, release.DownloadUrls, progress, cancel).ConfigureAwait(false);
            cancel.ThrowIfCancellationRequested();
            string temporary = SelectionPath + "." + Guid.NewGuid().ToString("N") + ".tmp";
            try
            {
                System.IO.File.WriteAllText(temporary, JsonConvert.SerializeObject(release, Formatting.Indented), new UTF8Encoding(false));
                if (System.IO.File.Exists(SelectionPath)) System.IO.File.Replace(temporary, SelectionPath, null);
                else System.IO.File.Move(temporary, SelectionPath);
            }
            finally { if (System.IO.File.Exists(temporary)) System.IO.File.Delete(temporary); }
        }
    }
}
