using System;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using Newtonsoft.Json;

namespace DomiCube.PhonemeMatching
{
    /// <summary>Only model releases with the current input/output contract may replace the installed model.</summary>
    public sealed class SpeechModelRelease
    {
        public const string RepositoryName = "rnrdus5642/Audio-Recognition";
        public const string Contract = "ko-child-jamo69-sentis1-16k-40000";
        public const string VocabularyHash = "8952ce4aa284d9049cf00b032403bfb578c5f8917c67c0362b6ac7ead5efd713";
        [JsonProperty("file")] public string File;
        [JsonProperty("bytes")] public long Bytes;
        [JsonProperty("sha256")] public string Sha256;
        [JsonProperty("tag")] public string Tag;
        [JsonProperty("repository")] public string Repository;
        [JsonProperty("compatibility")] public string Compatibility;
        [JsonProperty("vocabulary_sha256")] public string VocabularySha256;
        [JsonProperty("parts")] public Part[] Parts;
        public sealed class Part
        {
            [JsonProperty("name")] public string Name;
            [JsonProperty("bytes")] public long Bytes;
        }
        [JsonIgnore] public int Revision
        {
            get
            {
                var match = Regex.Match(Tag ?? "", @"^model-v(\d+)-");
                return match.Success && int.TryParse(match.Groups[1].Value, out int value) ? value : 0;
            }
        }
        [JsonIgnore] public string[] DownloadUrls => Parts.Select(part =>
            "https://github.com/" + RepositoryName + "/releases/download/" + Tag + "/" + part.Name).ToArray();
        public string PathIn(string directory) { Validate(); return Path.Combine(directory, File); }
        public void Validate()
        {
            bool known = Tag == "model-v4-child-jamo-epoch3-sentis1" && File == SharedSpeechModel.FileName
                && Bytes == SharedSpeechModel.Bytes && Sha256 == SharedSpeechModel.Sha256;
            bool compatible = Compatibility == Contract && VocabularySha256 == VocabularyHash;
            if (Repository != RepositoryName || (!known && !compatible) || Revision < 4
                || !Regex.IsMatch(Tag ?? "", @"^model-v\d+-[a-zA-Z0-9_-]+$")
                || !Regex.IsMatch(File ?? "", @"^[a-zA-Z0-9][a-zA-Z0-9_-]*\.sentis$")
                || !Regex.IsMatch(Sha256 ?? "", "^[a-f0-9]{64}$") || Bytes <= 0 || Bytes > 16L * 1024 * 1024 * 1024
                || Parts == null || Parts.Length == 0 || Parts.Length > 16
                || Parts.Any(p => p == null || p.Bytes <= 0 || p.Bytes > Bytes
                    || !Regex.IsMatch(p.Name ?? "", "^" + Regex.Escape(File) + @"\.part[1-9][0-9]*$"))
                || Parts.Select(p => p.Name).Distinct().Count() != Parts.Length
                || Parts.Sum(p => p.Bytes) != Bytes)
                throw new InvalidDataException("현재 앱과 호환되는 음성 모델 배포 정보가 아닙니다.");
        }
        public static SpeechModelRelease Bundled => new SpeechModelRelease
        {
            File = SharedSpeechModel.FileName, Bytes = SharedSpeechModel.Bytes, Sha256 = SharedSpeechModel.Sha256,
            Tag = "model-v4-child-jamo-epoch3-sentis1", Repository = RepositoryName,
            Compatibility = Contract, VocabularySha256 = VocabularyHash,
            Parts = new[] { new Part { Name = SharedSpeechModel.FileName + ".part1", Bytes = 2000000000L },
                new Part { Name = SharedSpeechModel.FileName + ".part2", Bytes = SharedSpeechModel.Bytes - 2000000000L } }
        };
    }
}
