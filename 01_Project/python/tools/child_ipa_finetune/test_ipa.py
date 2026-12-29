import unittest
import unicodedata
import common
import runtime
from compare import jamo_decoder
from ipa_watch import evaluation_text


class IPAContractTests(unittest.TestCase):
    def test_baseline_ctc_decode_then_same_rules(self):
        vocab=common.read(common.PREP/'baseline-vocab.json')
        convert=jamo_decoder(vocab)
        for text in ('책','잡아','북채','실로폰 채','할머니','쳐','흙 덮어'):
            tokens=[vocab['|' if ch==' ' else ch] for ch in unicodedata.normalize('NFD',text)]
            self.assertEqual(convert([v for t in tokens for v in (t,t,0)]),common.phonemize(text))
        self.assertEqual(convert([0,0]),[])

    def test_phone_metric_not_unicode_or_cer(self):
        state={'groups':{},'speakers':{}}
        for key in ('all','age:3','age:4','age:5','age:6'):
            counts=runtime.empty_score()
            runtime.add_score(counts,['tɕʰ','ɛ','k̚'],['tɕ','ɛ','k̚'],1.)
            state['groups'][key]=counts
        score=runtime.finish_score(state)
        self.assertAlmostEqual(score['macro_per'],1/3)
        self.assertEqual(score['nonblank_fraction'],1.)
        rendered=evaluation_text(score)
        self.assertIn('33.33%',rendered)
        self.assertIn('PER',rendered)
        self.assertNotIn('평균 CER',rendered)
        with self.assertRaises(TypeError):runtime.add_score(runtime.empty_score(),'abc',[],1.)


if __name__=='__main__':unittest.main()
