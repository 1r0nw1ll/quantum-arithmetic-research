"""Regression checks for the complete discrete mod-24 phase observer."""
from math import gcd
import unittest
from qa_arithmetic import PhaseObserver24, LiftedState24, qa_step
from qa_arithmetic.phase_observer24 import CertificateError, observation, observation_step


class Mod24PhaseObserverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = PhaseObserver24()
        cls.states = [(b,e) for b in range(1,25) for e in range(1,25)]

    def test_roundtrip_and_canonical_step_on_every_state(self):
        for pair in self.states:
            lifted = self.model.encode(pair)
            self.assertEqual(self.model.decode(lifted), pair)
            self.assertEqual(self.model.decode(self.model.advance(lifted)), qa_step(*pair,24))
            self.assertEqual(self.model.advance(lifted).observation, observation_step(lifted.observation))

    def test_explicit_legacy_clock_and_zero_adapter(self):
        for b,e in self.states:
            lifted = self.model.encode_zero((b%24,e%24))
            advanced = self.model.advance(lifted,generator="T2")
            self.assertEqual(advanced,self.model.advance(lifted,2,generator="T"))
            self.assertEqual(self.model.decode_zero(advanced),((b+e)%24,(b+2*e)%24))

    def test_half_period_and_conjugation_remain_distinct(self):
        for pair in self.states:
            if gcd(*pair,24)!=1:
                continue
            lifted = self.model.encode(pair)
            half = self.model.advance(lifted,12)
            conjugate = self.model.advance(lifted,generator="C")
            self.assertEqual(half.phase,lifted.phase^6)
            self.assertEqual(conjugate.phase,lifted.phase^4)
            self.assertNotEqual(half,conjugate)
            self.assertEqual(self.model.advance(lifted,24),lifted)

    def test_raw_packet_collision_requires_E(self):
        left,right=(24,2),(24,4)
        self.assertEqual(observation(left)[:3],observation(right)[:3])
        self.assertNotEqual(observation(left),observation(right))
        self.assertNotEqual(observation(qa_step(*left,24))[:3],observation(qa_step(*right,24))[:3])
        self.assertEqual(len(self.model.rows),50)

    def test_all_intermediate_states_over_one_global_period(self):
        for pair in self.states:
            lifted=self.model.encode(pair)
            truth=pair
            for _ in range(24):
                truth=qa_step(*truth,24)
                lifted=self.model.advance(lifted)
                self.assertEqual(lifted,self.model.encode(truth))

    def test_invalid_QA_coordinates_and_phase_are_rejected(self):
        for pair in ((0,2),(1.0,2),(True,2),(25,2)):
            with self.assertRaises(CertificateError):
                self.model.encode(pair)
        initial=self.model.encode((1,2))
        with self.assertRaises(CertificateError):
            self.model.decode(LiftedState24(initial.observation,16))
        with self.assertRaises(CertificateError):
            self.model.advance(initial,generator="unknown")


if __name__=="__main__":
    unittest.main()
