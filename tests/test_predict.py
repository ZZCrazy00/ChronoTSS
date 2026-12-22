import tempfile
import unittest
from pathlib import Path
import numpy as np
import predict as p


class PredictionTests(unittest.TestCase):
    def test_orientation(self):
        seq = 'A'*50000 + 'G' + 'T'*49999
        self.assertEqual(p.encode(seq,'+')[2,50000],1)
        self.assertEqual(p.encode(seq,'-')[1,49999],1)
        self.assertFalse(p.encode('N'*100000,'+').any())

    def test_invalid(self):
        for seq in ['AGTC','A'*99999+'U']:
            with self.assertRaises(ValueError):
                p.encode(seq,'+')

    def test_bed(self):
        with tempfile.TemporaryDirectory() as d:
            genome = Path(d)/'demo.fa'
            bed = Path(d)/'sites.bed'
            genome.write_text('>chrA\nACGT\n')
            bed.write_text('chrA\t0\t1\tx\t0\t+\nchrA\t3\t4\ty\t0\t-\n')
            a,b = list(p.bed_records(bed,genome))
            self.assertEqual(a[2][50000:50004],'ACGT')
            self.assertEqual(p.encode(b[2],b[1])[0,49999],1)
            bed.write_text('chrA\t1\t3\tbad\t0\t+\n')
            with self.assertRaises(ValueError):
                list(p.bed_records(bed,genome))

    def test_species(self):
        for sp in p.SPECIES:
            model = p.Predictor(sp,'cpu',None)
            self.assertEqual(len(model.labels),6 if sp=='macaque' else 7)
            if sp=='pig':
                self.assertEqual(model.labels[-3:],['5-8cells','~16cells','Morula'])
            self.assertTrue((model.std>0).all())

    def test_fasta(self):
        name, strand, seq = next(p.fasta_records(p.ROOT/'examples/demo.fa','+'))
        self.assertEqual(len(seq),100000)
        self.assertEqual(name,'example_synthetic')

    def test_local_window(self):
        seq = next(p.fasta_records(p.ROOT/'examples/demo.fa','+'))[2]
        local = next(p.fasta_records(p.ROOT/'examples/demo_2114.fa','+'))[2]
        for strand in '+-':
            np.testing.assert_array_equal(p.encode(local,strand,True),
                                          p.encode(seq,strand)[:,48943:51057])
        with self.assertRaises(ValueError):
            p.encode(local,'+')
        with self.assertRaises(ValueError):
            p.encode(seq,'+',True)

    def test_local_predictions(self):
        seq = next(p.fasta_records(p.ROOT/'examples/demo_2114.fa','+'))[2]
        batch = [p.encode(seq,strand,True) for strand in '+-']
        for sp in p.SPECIES:
            model = p.Predictor(sp,'cpu',None)
            _, totals, _, prob, rpm = model.predict(batch,local_only=True)
            self.assertEqual(prob.shape,(2,len(model.labels),1000))
            np.testing.assert_allclose(prob.sum(-1),1,atol=1e-6)
            np.testing.assert_allclose(rpm.sum(-1),totals,rtol=1e-5)
