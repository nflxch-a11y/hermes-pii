"""R4/R5: Australian recognizers and false-positive guards with the real offline detector.

All names, numbers, and addresses are invented. Checksummed identifiers were generated
randomly for these tests and are not known to belong to anyone.
"""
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


class PositiveCases(unittest.TestCase):
    def assert_redacted(self, cases, placeholder):
        for sentence, value in cases:
            with self.subTest(sentence=sentence):
                result = redact(sentence)
                self.assertNotIn(value, result)
                self.assertIn(placeholder, result, result)

    def test_au_mobile_formats(self):
        numbers = ["0412 345 678", "0412345678", "0412-345-678", "+61 412 345 678", "+61412345678",
                   "(+61) 412 345 678", "0061 412 345 678", "+61 (0)412 345 678", "04 1234 5678"]
        self.assert_redacted([(f"Call me on {n} after five.", n) for n in numbers], "<AU_PHONE_NUMBER>")

    def test_au_landline_formats(self):
        numbers = ["(02) 9876 5432", "03 9123 4567", "0798765432", "+61 8 9123 4567", "(08) 8123-4567",
                   "+61 2 9876 5432", "+61298765432"]
        self.assert_redacted([(f"Phone: {n}", n) for n in numbers], "<AU_PHONE_NUMBER>")
        self.assertEqual(redact("Ph 03 9123 4567, mob 0412 345 678"), "Ph <AU_PHONE_NUMBER>, mob <AU_PHONE_NUMBER>")

    def test_tfn(self):
        cases = [("TFN: 852 036 478", "852 036 478"), ("Tax file number 423465565", "423465565"),
                 ("My TFN is 976-895-084.", "976-895-084"), ("TFN 90974775", "90974775"),
                 ("tax file no. 914 819 04", "914 819 04")]
        self.assert_redacted(cases, "<AU_TFN>")

    def test_abn_always_including_merchant_receipts(self):
        cases = [("ABN 68 374 795 786", "68 374 795 786"), ("ABN: 85415565085", "85415565085"),
                 ("WOOLWORTHS METRO  ABN 36 144 343 871", "36 144 343 871"),
                 ("Supplier 68 374 795 786 Tax Invoice", "68 374 795 786"),
                 ("A.B.N. 85 415 565 085", "85 415 565 085")]
        self.assert_redacted(cases, "<AU_ABN>")
        self.assertIn("WOOLWORTHS METRO", redact("WOOLWORTHS METRO  ABN 36 144 343 871"))

    def test_acn(self):
        cases = [("ACN 386 534 265", "386 534 265"), ("ACN: 383409407", "383409407"),
                 ("Example Pty Ltd (A.C.N. 454 020 716)", "454 020 716")]
        self.assert_redacted(cases, "<AU_ACN>")

    def test_medicare(self):
        cases = [("Medicare: 2043 09785 7", "2043 09785 7"), ("Medicare card 4793153573", "4793153573"),
                 ("Medicare no 4793 15357 3-1", "4793 15357 3-1"), ("Card 4793153573/2 medicare", "4793153573/2"),
                 ("Number 2043 09785 7 on the card", "2043 09785 7")]
        self.assert_redacted(cases, "<AU_MEDICARE>")
        self.assertNotIn("-1", redact("Medicare no 4793 15357 3-1"))

    def test_bsb_and_account(self):
        result = redact("BSB: 123-456 Account Number: 12345678")
        self.assertEqual(result, "BSB: <AU_BSB> Account Number: <AU_BANK_ACCOUNT>")
        self.assert_redacted([("BSB 734 912", "734 912"), ("bsb 482913", "482913"),
                              ("Branch (BSB) number 062-111.", "062-111")], "<AU_BSB>")
        self.assert_redacted([("Acc No 987654321", "987654321"), ("A/C 10293847", "10293847"),
                              ("Account: 1234 5678", "1234 5678"), ("Acct #: 556677", "556677"),
                              ("Account Number\n0012345678", "0012345678")], "<AU_BANK_ACCOUNT>")
        result = redact("Pay to 123-456 10293847 by Friday.")
        self.assertNotIn("10293847", result)
        self.assertNotIn("123-456", result)

    def test_driver_licences(self):
        cases = [("Driver licence no: 12345678 (NSW)", "12345678"), ("VIC licence number 987654321", "987654321"),
                 ("QLD Licence 123456789", "123456789"), ("WA DL 1234567", "1234567"),
                 ("SA driver's license: S12345", "S12345"), ("TAS Lic No A12345", "A12345"),
                 ("ACT licence 1234567890", "1234567890"), ("NT licence number 1234567", "1234567"),
                 ("Licence No. 123 456 789", "123 456 789")]
        self.assert_redacted(cases, "<AU_DRIVER_LICENCE>")

    def test_street_addresses_single_line(self):
        addresses = [
            "12 Example Street, Springfield NSW 2150",
            "Unit 4/56 Sample Ave, Fakeville VIC 3999",
            "Level 3, 100 Imaginary Rd, Nowhere QLD 4000",
            "Lot 12 Pretend Hwy, Dreamtown WA 6000",
            "12-14 Faux Cres Mockton SA 5000",
            "88 Placeholder Tce, Mocksville, New South Wales 2999",
            "3/21A Fictional Pde, Testburg TAS 7000",
            "Shop 2, 5 Invented Esp, Seaside Heights, Queensland 4999",
            "1 Wallaby Way",
            "42 Example Street",
        ]
        for address in addresses:
            with self.subTest(address=address):
                result = redact(f"Please deliver to {address} on Monday.")
                self.assertEqual(result, "Please deliver to <AU_ADDRESS> on Monday.")

    def test_street_types(self):
        types = ["St", "Street", "Rd", "Road", "Ave", "Avenue", "Cres", "Crescent", "Ct", "Court", "Pl", "Place",
                 "Dr", "Drive", "Pde", "Parade", "Tce", "Terrace", "Hwy", "Highway", "Blvd", "Boulevard", "Way",
                 "Lane", "Cl", "Close", "Esp", "Esplanade", "Cct", "Circuit", "Gr", "Grove", "Ln", "Sq", "Bvd"]
        for street_type in types:
            with self.subTest(street_type=street_type):
                result = redact(f"Address: 7 Example {street_type}, Springfield VIC 3999.")
                self.assertEqual(result, "Address: <AU_ADDRESS>.")

    def test_postal_boxes(self):
        for box in ("PO Box 1234, Testville TAS 7000", "P.O. Box 55 Sampleton NT 0800",
                    "Locked Bag 5, Mockford NSW 2999", "GPO Box 99 Canberra ACT 2601", "PO Box 77"):
            with self.subTest(box=box):
                self.assertEqual(redact(f"Mail: {box}."), "Mail: <AU_ADDRESS>.")

    def test_multi_line_address_is_one_span(self):
        text = "Bill to:\nJANE CITIZEN\n7 EXAMPLE PDE\nSPRINGFIELD QLD 4300\nAccount summary"
        result = redact(text)
        self.assertNotIn("7 EXAMPLE PDE", result)
        self.assertNotIn("SPRINGFIELD", result)
        self.assertNotIn("4300", result)
        self.assertEqual(result.count("<AU_ADDRESS>"), 1)
        self.assertIn("Account summary", result)
        text = "Unit 9\n15 Sample Street\nFakeville VIC 3999"
        self.assertEqual(redact(text), "<AU_ADDRESS>")

    def test_locality_line_alone(self):
        self.assertEqual(redact("Mockton SA 5000"), "<AU_ADDRESS>")

    def test_existing_entities_still_work(self):
        result = redact("Contact Jane Citizen at jane.citizen@example.com, card 4111 1111 1111 1111, "
                        "IBAN GB82 WEST 1234 5698 7654 32, IP 203.0.113.7.")
        for placeholder in ("<PERSON>", "<EMAIL_ADDRESS>", "<CREDIT_CARD>", "<IBAN_CODE>", "<IP_ADDRESS>"):
            self.assertIn(placeholder, result)


class NegativeCases(unittest.TestCase):
    def assert_unchanged(self, text):
        self.assertEqual(redact(text), text)

    def test_business_numbers_stay(self):
        for text in ("Call 13 22 21 for help.", "Call 1300 123 456 today.", "Freecall 1800 987 654.",
                     "Phone 131 234 anytime", "Ring 1300123456 or 1800-987-654"):
            with self.subTest(text=text):
                self.assert_unchanged(text)

    def test_amounts_dates_and_times_stay(self):
        for text in ("Total $1,234.56", "TOTAL AUD 45.00", "Subtotal 45.00", "GST included $112.23",
                     "GST 10% $4.09", "Qty 2 x 1.25", "Rounding -0.02", "Date: 12/12/2026 14:32",
                     "Due date 12 Dec 2026", "Billing period 2026-11-12 to 2026-12-12",
                     "Paid 12.12.2026 at 9:05am", "Discount 15%", "Amount due $ 1234567.89",
                     "Balance 2,345,678.00", "Usage 1234567 kWh"):
            with self.subTest(text=text):
                self.assert_unchanged(text)

    def test_merchants_and_products_stay(self):
        texts = [
            "Purchased at Woolworths, Coles, Bunnings Warehouse, JB Hi-Fi and Kmart.",
            "Bills from Origin Energy, Telstra and Urban Utilities are due.",
            "WOOLWORTHS METRO",
            "BUNNINGS WAREHOUSE",
            "TIM TAM ORIGINAL 200G        4.50",
            "BANANAS CAVENDISH 1.2KG @ 3.90/KG  4.68",
            "SKU 4012345 HAMMER CLAW 16OZ  19.98",
            "Dan Murphy's receipt",
            "Chemist Warehouse order shipped",
        ]
        for text in texts:
            with self.subTest(text=text):
                self.assert_unchanged(text)

    def test_reference_numbers_stay(self):
        for text in ("Invoice No: INV-20261212-0042", "Invoice number 68374795786", "Receipt 000123456",
                     "Order #852036478", "Customer Reference Number: 4012345678",
                     "Customer reference: 0298765432", "Ref 1234 5678", "Barcode 9300601234567",
                     "Transaction ID 2043097857", "Order number 87517464505", "Receipt no. 123-456"):
            with self.subTest(text=text):
                self.assert_unchanged(text)

    def test_card_fragments_and_checksum_failures_stay(self):
        # "Medicare: <bad checksum>" is not listed here on purpose: the generic phone recognizer
        # still treats any 10-digit run as a possible phone number, and erring on redaction is safer.
        for text in ("Card: **** **** **** 1234", "Visa ending 1234", "xxxx-xxxx-xxxx-4321",
                     "TFN: 589 676 120", "ACN 512 254 097",
                     "Part 123-456 in stock", "licence expiry 12/12/2026", "Licence class C"):
            with self.subTest(text=text):
                self.assert_unchanged(text)

    def test_unlabelled_nine_digit_numbers_stay(self):
        self.assert_unchanged("Reference 734141603 was issued")
        self.assert_unchanged("Item 734 141 603 shipped")

    def test_technical_text_stays(self):
        for text in ("See /Users/example/project/src/main.py line 12.",
                     "Call getUserName() and then user_name.strip() in Config.load.",
                     "class InvoiceParser(BaseParser): pass",
                     "Run `git commit -m 'Fix parser'` then push."):
            with self.subTest(text=text):
                self.assert_unchanged(text)

    def test_full_receipt(self):
        receipt = "\n".join([
            "WOOLWORTHS METRO",
            "Tax Invoice",
            "Date: 12/12/2026 14:32",
            "Invoice No: INV-20261212-0042",
            "TIM TAM ORIGINAL 200G        4.50",
            "MILK FULL CREAM 2L           3.10",
            "Qty 2 x 1.25                 2.50",
            "Subtotal                   $10.10",
            "GST included                $0.92",
            "TOTAL AUD 10.10",
            "EFTPOS Card: **** 1234",
            "Thank you for shopping with us",
        ])
        self.assert_unchanged(receipt)


class PersonTests(unittest.TestCase):
    def test_person_names_are_still_redacted(self):
        for text, name in (("My name is Jane Citizen and I live here.", "Jane Citizen"),
                           ("Dear Mr Samuel Example,", "Samuel Example")):
            with self.subTest(text=text):
                result = redact(text)
                self.assertNotIn(name, result)
                self.assertIn("<PERSON>", result)

    def test_name_after_staff_label(self):
        self.assertEqual(redact("Served by: Priya Placeholder"), "Served by: <PERSON>")

    def test_organizations_and_locations_are_off_by_default(self):
        self.assertEqual(redact("I flew to Melbourne with Qantas."), "I flew to Melbourne with Qantas.")

    def test_ner_entities_setting(self):
        from hermes_pii.redactor import PresidioRedactor
        redactor = PresidioRedactor("en", "en_core_web_sm", 0.4, ner_entities=["PERSON", "LOCATION"], name_second_pass=False)
        self.assertIn("<LOCATION>", redactor.redact("I moved to Melbourne in 2020."))
        none = PresidioRedactor("en", "en_core_web_sm", 0.4, ner_entities=[], name_second_pass=False)
        self.assertEqual(none.redact("My name is Jane Citizen."), "My name is Jane Citizen.")


class DeterminismAndChunking(unittest.TestCase):
    SAMPLE = ("Jane Citizen, 12 Example Street, Springfield NSW 2150, 0412 345 678, "
              "ABN 68 374 795 786, jane.citizen@example.com")

    def test_redaction_is_deterministic(self):
        from hermes_pii.redactor import PresidioRedactor
        other = PresidioRedactor("en", "en_core_web_sm", 0.4, name_second_pass=False)
        outputs = {redact(self.SAMPLE) for _ in range(3)} | {other.redact(self.SAMPLE)}
        self.assertEqual(len(outputs), 1)

    def test_long_text_is_chunked_on_line_boundaries(self):
        from hermes_pii.redactor import PresidioRedactor
        redactor = PresidioRedactor("en", "en_core_web_sm", 0.4, max_chunk_chars=300, name_second_pass=False)
        lines = [f"Row {i}: contact person{i}@example.com or 0412 345 678" for i in range(60)]
        text = "\n".join(lines) + "\n"
        result = redactor.redact(text)
        self.assertEqual(result.count("\n"), text.count("\n"))
        self.assertNotIn("@example.com", result)
        self.assertNotIn("0412 345 678", result)
        self.assertEqual(result.count("<EMAIL_ADDRESS>"), 60)

    def test_single_line_longer_than_chunk_and_model_max_length(self):
        from hermes_pii.redactor import PresidioRedactor
        redactor = PresidioRedactor("en", "en_core_web_sm", 0.4, name_second_pass=False)
        redactor._nlp.max_length = 500
        text = " ".join(f"word{i} user{i}@example.com" for i in range(200))
        self.assertGreater(len(text), 2000)
        result = redactor.redact(text)
        self.assertNotIn("@example.com", result)
        self.assertEqual(result.count("<EMAIL_ADDRESS>"), 200)


if __name__ == "__main__":
    unittest.main()
