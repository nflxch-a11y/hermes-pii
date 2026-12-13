"""N3: amounts, table columns, reference codes, person-like business names and product varieties
stay readable after the first pass. Every name, business, number and product here is invented."""
import socket
import unittest
from unittest.mock import patch

from presidio_analyzer import RecognizerResult

from hermes_pii import guards
from hermes_pii.redactor import filter_results

REDACTOR = None


def setUpModule():
    global REDACTOR
    from hermes_pii.redactor import PresidioRedactor
    with patch.object(socket.socket, "connect", side_effect=AssertionError("network forbidden")):
        REDACTOR = PresidioRedactor("en", "en_core_web_sm", 0.4, name_second_pass=False)


def redact(text):
    with patch.object(socket.socket, "connect", side_effect=AssertionError("network forbidden")):
        return REDACTOR.redact(text)


def _result(entity, text, fragment):
    start = text.index(fragment)
    return RecognizerResult(entity_type=entity, start=start, end=start + len(fragment), score=0.9)


class NumericGuards(unittest.TestCase):
    def test_numeric_matches_never_cross_amounts_or_columns(self):
        line = "3    481207   Garden Hose Reel 30m     79.90    239.70"
        for entity in ("PHONE_NUMBER", "AU_PHONE_NUMBER", "AU_BANK_ACCOUNT", "CREDIT_CARD"):
            with self.subTest(entity=entity):
                self.assertEqual(filter_results(line, [_result(entity, line, "79.90    239.70")]), [])
                self.assertEqual(filter_results(line, [_result(entity, line, "3    481207")]), [])

    def test_currency_and_integer_part_of_amount(self):
        text = "Total due $1234 5678 or 4471 2290.55 now"
        self.assertEqual(filter_results(text, [_result("PHONE_NUMBER", text, "1234 5678")]), [])
        self.assertEqual(filter_results(text, [_result("PHONE_NUMBER", text, "4471 2290")]), [])

    def test_reference_code_continuation_is_not_a_phone(self):
        text = "Notice no RN-2031-447120     Date of issue 2 May 2031"
        self.assertEqual(filter_results(text, [_result("PHONE_NUMBER", text, "2031-447120")]), [])

    def test_real_phone_still_kept(self):
        text = "Call Wren on 0491 570 156 after 5pm"
        kept = filter_results(text, [_result("AU_PHONE_NUMBER", text, "0491 570 156")])
        self.assertEqual(len(kept), 1)

    def test_amount_columns_survive_full_pipeline(self):
        text = ("Qty  Code     Description                 Unit     Total\n"
                "2    662917   Exterior Acrylic Satin 4L     89.40    178.80\n"
                "1    770031   Roller Tray Kit               14.95     14.95\n")
        out = redact(text)
        for amount in ("89.40", "178.80", "14.95"):
            self.assertIn(amount, out)


class BusinessNames(unittest.TestCase):
    def test_business_context_helper(self):
        cases = ["Kettering & Vale Butchers", "Rosalind's Kitchen", "Ferraday Family Bakery", "O'Brannigan Tyres",
                 "Tsiolkas Electrical", "Okonjo Brothers"]
        for name in cases:
            with self.subTest(name=name):
                first = name.split()[0].split("'s")[0]
                self.assertTrue(guards.business_context(name, 0, len(first)))

    def test_column_gap_ends_a_business_name(self):
        text = "Prop. Dimitra Kallis   Electrical Contractor"
        self.assertFalse(guards.business_context(text, 6, 20))

    def test_person_like_business_names_survive(self):
        for text in ("Thanks for shopping at Kettering & Vale Butchers today.",
                     "Dinner at Rosalind's Kitchen was lovely.",
                     "Order from Ferraday Family Bakery today.",
                     "Wheel alignment by O'Brannigan Tyres.",
                     "Bluewattle Chemist Fairhaven"):
            with self.subTest(text=text):
                self.assertEqual(redact(text), text)

    def test_people_still_redacted_next_to_businesses(self):
        out = redact("Customer: Rosalind Ferraday\nThanks for shopping at Ferraday Family Bakery.")
        self.assertIn("Customer: <PERSON>", out)
        self.assertIn("Ferraday Family Bakery", out)


class ProductVarieties(unittest.TestCase):
    def test_product_varieties_survive(self):
        for text in ("I bought Granny Smith apples and Earl Grey tea for the picnic.",
                     "We had a Caesar salad and Wagyu beef burgers.",
                     "Apples Pink Lady 1kg"):
            with self.subTest(text=text):
                self.assertEqual(redact(text), text)

    def test_cue_overrides_quantity_line(self):
        self.assertIn("<PERSON>", redact("Served by: Marisol Quenby   2 x 500g"))


if __name__ == "__main__":
    unittest.main()
