import unittest
from .build import parse
from baseline.metrics import evaluate_targets


class IdentitySetTests(unittest.TestCase):
    def test_order_and_duplicates_do_not_change_label(self):
        self.assertEqual(parse('group_l,g'), parse('group_g,l,g'))
        metric = evaluate_targets(['group_l,g'], ['group_g,l'])
        self.assertEqual(metric['target_exact_match'], 1.0)

    def test_umbrella_atomic(self):
        scope, ids = parse('individual_lgbtqia+,g,nb')
        self.assertEqual(ids, frozenset(('g','nb','lgbtqia+')))
        self.assertNotEqual(parse('group_lgbtqia+'), parse('group_l,g,b,t,q,i,a'))

    def test_invalid_not_silently_dropped(self):
        for target in ('group_g,x', 'none', 'group_', 'person_g'):
            with self.assertRaises(ValueError): parse(target)


if __name__ == '__main__': unittest.main()
