"""Stage-4 recall improvements (category-level feedback). All data is invented."""
import socket
import unittest
from unittest.mock import patch

REDACTOR = None


def setUpModule():
    global REDACTOR
    from hermes_pii.redactor import PresidioRedactor
    with patch.object(socket.socket, "connect", side_effect=AssertionError("network forbidden")):
        REDACTOR = PresidioRedactor("en", "en_core_web_sm", 0.4, name_second_pass=False)


def redact(text):
    with patch.object(socket.socket, "connect", side_effect=AssertionError("network forbidden")):
        return REDACTOR.redact(text)


class LabelledNames(unittest.TestCase):
    def test_names_after_labels_and_titles(self):
        cases = [
            ("Customer: JANE CITIZEN", "Customer: <PERSON>"),
            ("PATIENT: NGUYEN THI MINH ANH", "PATIENT: <PERSON>"),
            ("Attn: R Placeholder", "Attn: <PERSON>"),
            ("Served by: Priya", "Served by: <PERSON>"),
            ("Cashier   Mohammed", "Cashier   <PERSON>"),
            ("Account holder: Giulia Rossi-Bianchi", "Account holder: <PERSON>"),
            ("Policy holder Wei Zhang", "Policy holder <PERSON>"),
            ("Dr Konstantinos Papadopoulos will call.", "Dr <PERSON> will call."),
            ("Mr Seamus McPlaceholder", "Mr <PERSON>"),
            ("Prepared by: Aroha O'Sample", "Prepared by: <PERSON>"),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(redact(text), expected)

    def test_name_lists(self):
        result = redact("Dependants: Tom Citizen, Lily Citizen and Sam Example")
        self.assertEqual(result, "Dependants: <PERSON>, <PERSON> and <PERSON>")
        table = "Employee         Hours\nJane Citizen     38\nWei Zhang        20\n\nTotal hours 58"
        result = redact(table)
        self.assertNotIn("Jane Citizen", result)
        self.assertNotIn("Wei Zhang", result)
        for kept in ("Employee", "Hours", "38", "20", "Total hours 58"):
            self.assertIn(kept, result)
        result = redact("Family members:\nAnh Tran\nMinh Tran\n")
        # Adjacent detections may merge into one placeholder (union masking); both names must go.
        self.assertNotIn("Anh Tran", result)
        self.assertNotIn("Minh Tran", result)
        self.assertTrue(result.startswith("Family members:\n<PERSON>"))

    def test_all_caps_name_above_address(self):
        result = redact("Bill to:\nJANE CITIZEN\n7 EXAMPLE PDE\nSPRINGFIELD QLD 4300")
        self.assertNotIn("JANE CITIZEN", result)
        self.assertNotIn("EXAMPLE PDE", result)

    def test_label_guards(self):
        for text in ("Customer Service: 13 22 21", "Customer Number: 12345", "Company Name: Example Pty Ltd",
                     "Contact us at the store", "Attention: Accounts Payable", "Store Name: Woolworths Metro",
                     "Member Rewards: 120 points", "Customer copy", "Name of product: TIM TAM ORIGINAL"):
            with self.subTest(text=text):
                self.assertEqual(redact(text), text)


class NumericRecall(unittest.TestCase):
    def test_medicare_other_groupings(self):
        for text, value in (("Medicare 20430978571", "20430978571"), ("Medicare 2043 097 857", "2043 097 857"),
                            ("Card number 4793 153 573", "4793 153 573"), ("Card 47931535732", "47931535732")):
            with self.subTest(text=text):
                result = redact(text)
                self.assertNotIn(value, result)
                self.assertIn("<AU_MEDICARE>", result)
        self.assertEqual(redact("Transaction ID 2043097857"), "Transaction ID 2043097857")

    def test_abn_irregular_spacing(self):
        for text, value in (("ABN 683 747 957 86", "683 747 957 86"), ("ABN: 68 3747 95786", "68 3747 95786"),
                            ("Supplier 6837 4795 786", "6837 4795 786"), ("ABN 12 345 678 901", "12 345 678 901")):
            with self.subTest(text=text):
                result = redact(text)
                self.assertNotIn(value, result)
                self.assertIn("<AU_ABN>", result)
        self.assertEqual(redact("Order number 87517464505"), "Order number 87517464505")

    def test_driver_licence_label_variants(self):
        for text, value in (("Driver's Licence: 12345678", "12345678"), ("Drivers Lic 1234567", "1234567"),
                            ("Licence No.: A1234567", "A1234567"), ("Lic. No 98765432", "98765432"),
                            ("DL No. 1234567", "1234567"), ("NSW Driver Licence No. 12345678", "12345678"),
                            ("QLD DL 123456789", "123456789"), ("Driver’s licence (VIC) number: 987654321", "987654321")):
            with self.subTest(text=text):
                result = redact(text)
                self.assertNotIn(value, result)
                self.assertIn("<AU_DRIVER_LICENCE>", result)


class AddressRecall(unittest.TestCase):
    def test_letter_suffix_numbers(self):
        for text in ("Deliver to 12A Example Street, Springfield NSW 2150.", "Deliver to 12A Example Street.",
                     "Deliver to 12 B Example Rd, Springfield NSW 2150."):
            with self.subTest(text=text):
                self.assertEqual(redact(text).rstrip("."), "Deliver to <AU_ADDRESS>")

    def test_unknown_street_type_before_locality_line(self):
        self.assertEqual(redact("5 Wattle Bend\nSpringfield NSW 2150"), "<AU_ADDRESS>")
        self.assertEqual(redact("Unit 3, 9 Bellbird Gully\nFakeville VIC 3999"), "<AU_ADDRESS>")
        self.assertEqual(redact("Ship to: 14 Kookaburra Rest, Mockton SA 5000"), "Ship to: <AU_ADDRESS>")

    def test_store_name_line_is_not_swallowed(self):
        result = redact("WOOLWORTHS METRO\n123 Sample Mall\nSPRINGFIELD NSW 2150\nTax Invoice")
        self.assertEqual(result, "WOOLWORTHS METRO\n<AU_ADDRESS>\nTax Invoice")


if __name__ == "__main__":
    unittest.main()
