"""A presented label can locate a literal record, never supply a missing fact."""

import unittest

from gaia_agent.memory.citations import literal_texts, passages, reader_spans


class LabelledReadings(unittest.TestCase):
    def excerpts(self, material, finding):
        spans = reader_spans(material, finding)
        originals = passages(material)
        for span in spans:
            passage = originals[span["passage"]]
            self.assertEqual(span["text"], passage[span["start"]:span["end"]])
        row = dict(text=finding, provenance=dict(reader_generated=True, source_spans=spans))
        return list(literal_texts(row))

    def test_adjacent_label_and_value_recover_the_record_instead_of_navigation(self):
        material = ("Staff index: Jules Reed, Sam Pike. Partners: Oak House.\n"
                    "Jules Reed\nOak House\nSam Pike\nOak House\nPrivate footer.")
        finding = '- **Jules Reed** — “Oak House”\n- **Sam Pike** — “Oak House”'
        self.assertEqual(self.excerpts(material, finding), ["Jules Reed Oak House", "Sam Pike Oak House"])

    def test_presentation_can_vary_but_recovered_punctuation_is_literal(self):
        for source, answer in (
            ("Row 32: silver", 'Row 32: "silver"'),
            ("Gate 4 North", '1. __Gate 4__: "North"'),
            ("Weather station – open", '* *Weather station* – “open”'),
            ("Pressure -12 kPa", '• Pressure - "-12 kPa"'),
            ("Café bleu Blue Room", 'Café bleu | “Blue Room”'),
        ):
            with self.subTest(source=source, answer=answer):
                self.assertEqual(self.excerpts(source, answer), [source])

    def test_unavailable_labels_leave_only_the_original_quoted_detail(self):
        finding = '- **South Pier** — “Cedar”'
        for source in (
            "North Pier Cedar", "South Pier elsewhere. North Pier Cedar",
            "South Pier\n[…]\nCedar", "South Pier, Cedar", "Cedar South Pier",
            "FarSouth Pier Cedar", "South Pier via Cedar", "South PIER Cedar",
        ):
            with self.subTest(source=source):
                self.assertEqual(self.excerpts(source, finding), ["Cedar"])

    def test_emphasis_alone_and_invented_or_partial_quantities_are_not_support(self):
        for source, answer in (
            ("West Pier Cedar", "- **West Pier** — Cedar"),
            ("West Pier Cedar", 'West Pier: "Iron"'),
            ("Change -42", 'Change: "42"'),
            ("Total 14.5", 'Total: "14"'),
            ("Total 14/25", 'Total: "14"'),
            ("Stock 3,050", 'Stock: "3"'),
            ("East Carpentry", 'East: "Carp"'),
        ):
            with self.subTest(source=source, answer=answer):
                self.assertEqual(self.excerpts(source, answer), [])

    def test_unrelated_quotes_and_exact_lines_stay_separate(self):
        material = "Ferry roster.\n[…]\nEastern Terminal\n[…]\n08:15"
        finding = 'Ferry roster.\nThe stop was “Eastern Terminal” with departure at “08:15”.'
        self.assertCountEqual(self.excerpts(material, finding), ["Ferry roster.", "Eastern Terminal", "08:15"])

    def test_explicitly_separate_quotes_are_never_joined(self):
        self.assertEqual(self.excerpts("South Pier Cedar", '“South Pier”: “Cedar”'), ["South Pier", "Cedar"])
