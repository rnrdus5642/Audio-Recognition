"""Freeze the Korean Huge IPA experiment without altering original audio or runs."""
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[4]
SOURCE = Path(__file__).resolve().parent
ORIGINAL = SOURCE.parent / 'child_orthographic_finetune'
PREP = ROOT / '02_Datasets/학습준비/자모_원문라벨_3-6세'
ORIGINAL_MANIFESTS = PREP / 'manifests-20261027'
WORK = ROOT / '04_Models_and_Experiments/hubert-huge-ipa-20261214'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(temp, path)


def replace_once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def freeze_code():
    code = WORK / 'code'
    if code.exists():
        raise RuntimeError('Frozen code already exists; never overwrite a prepared/running experiment.')
    code.mkdir(parents=True)
    provenance = {}
    for name in ('common.py', 'data.py', 'runtime.py', 'checkpoints.py', 'train.py', 'test_core.py', 'preflight.py'):
        path = ORIGINAL / name
        shutil.copyfile(path, code / name)
        provenance[str(path.relative_to(ROOT))] = sha(path)
    extras = {
        'optim.py': SOURCE.parent / 'child_jamo_finetune/optim.py',
        'base_watch.py': SOURCE.parent / 'child_training_watch/watch.py',
    }
    for name, path in extras.items():
        shutil.copyfile(path, code / name)
        provenance[str(path.relative_to(ROOT))] = sha(path)
    phonetics = code / 'phonetics'
    phonetics.mkdir()
    (phonetics / '__init__.py').write_text('', encoding='utf-8')
    for name in ('rules.py', 'rules_data.py', 'jamo_ipa.py'):
        path = ROOT / '01_Project/python/build/g2p/ko' / name
        shutil.copyfile(path, phonetics / name)
        provenance[str(path.relative_to(ROOT))] = sha(path)
    for path in SOURCE.glob('*.py'):
        if path.name != 'prepare.py':
            shutil.copyfile(path, code / path.name)
            provenance[str(path.relative_to(ROOT))] = sha(path)

    path = code / 'common.py'
    text = path.read_text(encoding='utf-8')
    text = replace_once(text, 'Path(__file__).resolve().parents[4]', 'Path(__file__).resolve().parents[3]')
    text = replace_once(text, "PREP = ROOT / '02_Datasets/학습준비/자모_원문라벨_3-6세'\nWORK = ROOT / '04_Models_and_Experiments/orthographic-jamo-20261027'\nMANIFESTS = PREP / 'manifests-20261027'\nPLAN = ROOT / '01_Project/docs/data/orthographic-jamo-finetune-plan-20261027.json'",
        "WORK = ROOT / '04_Models_and_Experiments/hubert-huge-ipa-20261214'\nPREP = WORK / 'data'\nMANIFESTS = PREP / 'manifests'\nPLAN = WORK / 'recipe.json'")
    start, end = text.index('def encode(text):'), text.index('\ndef frames(samples):')
    text = text[:start] + '''def phonemize(text):
    from phonetics.rules import apply_rules
    from phonetics.jamo_ipa import hangul_to_ipa_phonemes
    return hangul_to_ipa_phonemes(apply_rules(text.strip()))


def encode(text):
    return [VOCAB[phone] for phone in phonemize(text)]


def decode(ids):
    units, previous = [], None
    for value in ids:
        value = int(value)
        if value != previous and value != 0:
            units.append(TOKENS[value])
        previous = value
    return units

''' + text[end:]
    path.write_text(text, encoding='utf-8', newline='\n')

    path = code / 'runtime.py'
    text = path.read_text(encoding='utf-8')
    text = text.replace('from common import CODE, ENCODER,', 'from common import CODE, ENCODER, VOCAB,')
    text = text.replace("sys.path.append(str(CODE.parent/'child_jamo_finetune'))", '# Optimizer is frozen next to this module.')
    text = text.replace('torch.nn.Linear(1280,69)', 'torch.nn.Linear(1280,len(VOCAB))')
    start, end = text.index('def empty_score():'), text.index('\n@torch.inference_mode()\ndef evaluate')
    scoring = (SOURCE / 'ipa_metrics.py').read_text(encoding='utf-8')
    text = text[:start] + scoring + '\n' + text[end:]
    text = text.replace("budget=320000,device='cuda'):", "budget=320000,device='cuda',decoder=decode):")
    text = text.replace("row=rows[i]; text=decode(ids[:width])", "row=rows[i]; text=decoder(ids[:width])")
    text = text.replace("row['text'],text,row['seconds']", "row['ipa'],text,row['seconds']")
    text = text.replace("if (run/'pause.request').exists():", "if (run/'pause.request').exists() or (run.parent/'pause.request').exists():")
    needle = "speaker=state['speakers'].setdefault(row['speaker_key'],{**empty_score(),'age':row['age']})"
    text = replace_once(text, needle, "if len(rows)<=2000:\n                    state.setdefault('predictions',[]).append({'record_id':row['record_id'],'text':row['text'],'reference_ipa':row['ipa'],'prediction_ipa':text})\n                " + needle)
    text = text.replace('macro_cer','macro_per').replace("['cer']", "['per']").replace("'cer':", "'per':")
    path.write_text(text, encoding='utf-8', newline='\n')

    path = code / 'train.py'
    text = path.read_text(encoding='utf-8')
    start, end = text.index('def configuration():'), text.index('\ndef contract(config):')
    text = text[:start] + "def configuration():\n    return read(WORK/'recipe.json')['training_configuration']\n\n" + text[end:]
    text = text.replace("CODE.parent/'child_jamo_finetune/optim.py'", "CODE/'optim.py'")
    text = text.replace("'branch_done':False", "'branch_done':True")
    text = text.replace('macro_cer','macro_per').replace('age3_cer','age3_per').replace("['cer']", "['per']")
    text = text.replace('NFC_no_space_CER_equal_age_v1', 'IPA_atomic_phone_PER_equal_age_v1')
    text = replace_once(text, "'optimizer_source':sha(CODE/'optim.py'),",
        "'optimizer_source':sha(CODE/'optim.py'),'frozen_code':{str(p.relative_to(CODE)):sha(p) for p in sorted(CODE.rglob('*.py'))},")
    # Same original maximum of three dataset equivalents. No repeat of the already
    # decided age-distribution branch. Selection uses development PER only.
    text = text.replace("durable_json(self.run/'recipe.json',read(PLAN))", "durable_json(self.run/'recipe.json',read(PLAN))")
    text = replace_once(text, "self.state.update(stage='complete',status='complete')", "from compare import finish_comparison\n        self.progress(activity='comparing_existing_huge')\n        finish_comparison(self.model,self.head,self.run,self.config)\n        self.state.update(stage='complete',status='complete')")
    # Completion must not be announced before baseline and local-output comparisons.
    text = text.replace("dump(self.run/'result.json',{'status':'complete'", "dump(self.run/'trained-result.json',{'status':'complete'")
    path.write_text(text, encoding='utf-8', newline='\n')

    path = code / 'test_core.py'
    text = path.read_text(encoding='utf-8')
    start, end = text.index('    def test_all_hangul_roundtrip_and_repeats'), text.index('    def test_unequal_microbatches')
    text = text[:start] + '''    def test_ipa_tokens_and_ctc_repeats(self):
        for code in range(0xac00,0xd7a4):
            text=chr(code)
            ids=common.encode(text)
            self.assertEqual(common.decode([v for i in ids for v in (i,i,0)]),common.phonemize(text))
        token=common.VOCAB['tɕʰ']
        self.assertEqual(common.decode([token,token,0,token]),['tɕʰ','tɕʰ'])
        self.assertEqual(common.ctc_width([token,token]),3)
        self.assertEqual(common.decode([0,0]),[])
        self.assertEqual(common.normalize('  책!  놔요. '),'책 놔요')
        with self.assertRaises(ValueError):common.normalize('(NO:) 책')
        score=runtime.empty_score()
        runtime.add_score(score,['tɕʰ'],['tɕ'],1.)
        self.assertEqual(score['errors'],1)
        self.assertEqual(score['reference'],1)

''' + text[end:]
    text = text.replace('macro_cer','macro_per').replace("'cer':", "'per':")
    path.write_text(text, encoding='utf-8', newline='\n')
    # Exercise the new common metric, comparison decoder and report formatter too.
    path = code / 'preflight.py'
    text = path.read_text(encoding='utf-8').replace('import test_core', 'import test_core\nimport test_ipa')
    text = text.replace('unittest.defaultTestLoader.loadTestsFromModule(test_core)',
                        'unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromModule(m) for m in (test_core,test_ipa)])')
    path.write_text(text, encoding='utf-8', newline='\n')
    dump(WORK/'source-provenance.json', {'sources':provenance,
         'frozen':{str(p.relative_to(code)):sha(p) for p in sorted(code.rglob('*.py'))}})


def prepare_data():
    sys.path.insert(0, str(WORK/'code'))
    from phonetics import rules, jamo_ipa
    symbols = set(phone for table in (jamo_ipa.ONSET_IPA,jamo_ipa.NUCLEUS_IPA,jamo_ipa.CODA_IPA)
                  for seq in table.values() for phone in seq)
    vocabulary = {'<blank>':0, **{phone:i+1 for i,phone in enumerate(sorted(symbols))}}
    target = WORK/'data'; target.mkdir(exist_ok=True)
    dump(target/'vocab.json',vocabulary)
    for name in ('label-policy.json','speaker-splits.json','exclusion-policy.json'):
        shutil.copyfile(PREP/name,target/name)
    manifests=target/'manifests';manifests.mkdir(exist_ok=True)
    old_report=read(ORIGINAL_MANIFESTS/'report.json')
    report={'status':'preparing','source_manifest_hashes':{},'manifest_hashes':{},'counts':{},'hours':{},
            'age_counts':{},'longest':{},'ctc_invalid':0,'empty_labels':0,'vocabulary_size':len(vocabulary),
            'label_source':'Original Korean spelling labels, frozen project G2P, atomic IPA phones; no manual phonetic relabeling.',
            'audio':'Original paths and PCM unchanged; no files copied or recut.',
            'monitor_records':old_report['monitor_records']}
    begin=time.monotonic()
    for split in ('monitor','train','dev','test'):
        source=ORIGINAL_MANIFESTS/(split+'.jsonl.gz')
        assert sha(source)==old_report['manifest_hashes'][source.name]
        report['source_manifest_hashes'][source.name]=sha(source)
        count=0;seconds=0.;ages=Counter();longest=None
        final=manifests/source.name;temp=final.with_suffix('.gz.tmp')
        with gzip.open(source,'rt',encoding='utf-8') as incoming,gzip.open(temp,'wt',encoding='utf-8',compresslevel=3) as outgoing:
            for line in incoming:
                row=json.loads(line)
                phones=jamo_ipa.hangul_to_ipa_phonemes(rules.apply_rules(row['text'].strip()))
                ids=[vocabulary[x] for x in phones]
                width=row['samples']
                for kernel,stride in zip((10,3,3,3,3,2,2),(5,2,2,2,2,2,2)):
                    width=(width-kernel)//stride+1
                needed=len(ids)+sum(a==b for a,b in zip(ids,ids[1:]))
                if not ids or needed>width:
                    raise ValueError(f'No row may be silently dropped: {row["record_id"]}, target={needed}, frames={width}')
                row.update(ipa=phones,label_ids=ids)
                outgoing.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
                count+=1;seconds+=row['seconds'];ages[row['age']]+=1
                if longest is None or row['samples']>longest['samples']:longest=row
                if count%20000==0:
                    dump(WORK/'preparation-progress.json',{'split':split,'records':count,'elapsed_seconds':time.monotonic()-begin})
                    print(json.dumps({'split':split,'records':count}),flush=True)
        assert count==(old_report['monitor_records'] if split=='monitor' else old_report['counts'][split])
        os.replace(temp,final)
        report['counts'][split]=count;report['hours'][split]=seconds/3600
        report['age_counts'][split]=dict(ages);report['longest'][split]=longest
        report['manifest_hashes'][final.name]=sha(final)
    report['frozen_input_hashes']={p.name:sha(p) for p in target.glob('*.json')}
    report['status']='passed';report['elapsed_seconds']=time.monotonic()-begin
    dump(manifests/'report.json',report)
    return report


def main():
    assert ROOT.drive.upper()=='C:' and WORK.is_relative_to(ROOT)
    freeze_code()
    original=read(ROOT/'04_Models_and_Experiments/orthographic-jamo-20261027/main/contract.json')
    config=dict(original['configuration'])
    config.update(version='hubert-huge-ipa-20261214-v1',branch_audio_seconds=0,
                  long_training_authorized='User requested Huge direct IPA training and comparison on the same Korean data.')
    recipe={'purpose':'Compare Korean Huge direct IPA CTC against the existing Huge jamo-to-IPA pipeline.',
            'model':{'name':'team-lucid/hubert-xlarge-korean','model_sha256':original['model_sha256'],
                     'initialization':'Same original pretrained encoder; new randomly initialized IPA head. Not continued from child fine-tuned Huge.'},
            'training_configuration':config,
            'method':{'cnn':'frozen','transformer':'trainable after head warmup','head':'atomic IPA phone CTC, blank=0',
                      'word_separators':False,'age_sampling':'natural; do not repeat completed age-policy selection',
                      'labels':'Original normalized spelling labels converted using frozen current project G2P.',
                      'comparison_limit':'The original age-policy pilot is not repeated; natural sampling is fixed from its result. This is a practical same-data/recipe comparison, not an exact paired replay of the branching run.',
                      'original_software':original['software']},
            'evaluation':{'selection':'Same fixed development monitor; full dev PER selects checkpoint; test never used for selection.',
                          'metric':'Phone-list edit distance, age-equal macro PER. Not Unicode character error rate.',
                          'baseline':'Existing deployed Huge selected model converted with exactly the same frozen IPA rules.',
                          'local':'Same 129 whole recordings, no answer matcher or threshold; capture both IPA outputs.',
                          'deployment':'No changes to existing web, Unity, shared model library or releases.'}}
    dump(WORK/'recipe.json',recipe)
    report=prepare_data()
    baseline=ROOT/'04_Models_and_Experiments/orthographic-jamo-20261027/releases/epoch3-final-web-20261031'
    baseline_weights=baseline/'model.pt'
    baseline_sha=sha(baseline_weights)
    assert baseline_sha=='dfb082b533bd93bcd64913cf41e953fa0657a7b05cbb13118964fa0efde12982'
    shutil.copyfile(baseline/'vocab.json',WORK/'data/baseline-vocab.json')
    shutil.copyfile(ROOT/'04_Models_and_Experiments/hubert-output-comparison-20261214/selection.json',WORK/'data/local-selection.json')
    recipe['baseline']={'weights':str(baseline_weights.relative_to(ROOT)),'sha256':baseline_sha,
                        'vocab_sha256':sha(WORK/'data/baseline-vocab.json')}
    recipe['local_inputs']={'path':'04_Models_and_Experiments/hubert-base-word-qa-20261127/inputs.f32',
                            'selection_sha256':sha(WORK/'data/local-selection.json'),
                            'validation':'Every selected float32 input is verified against its SHA256 key at inference.'}
    report['frozen_input_hashes'].update({name:sha(WORK/'data'/name) for name in ('baseline-vocab.json','local-selection.json')})
    dump(WORK/'data/manifests/report.json',report)
    recipe['data']={'source_manifest_hashes':report['source_manifest_hashes'],'counts':report['counts'],'hours':report['hours']}
    dump(WORK/'recipe.json',recipe)
    reporting=read(ROOT/'04_Models_and_Experiments/hubert-base-distill-20261127/main/reporting/config.json')
    reporting.update(run_dir=str(WORK/'main'),experiment_name=WORK.name,
                     thread_id=os.environ.get('CODEX_THREAD_ID',reporting['thread_id']))
    dump(WORK/'main/reporting/config.json',reporting)
    dump(WORK/'preparation-progress.json',{'status':'complete','vocabulary_size':report['vocabulary_size'],'counts':report['counts']})
    print(json.dumps({'status':'prepared','work':str(WORK),'vocabulary_size':report['vocabulary_size'],'counts':report['counts']},ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
