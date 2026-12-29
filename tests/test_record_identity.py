"""Record punctuation may vary without widening literal source titles."""

import unittest

from gaia_agent.agents.planning.record_identity import identifier_in
from gaia_agent.agents.planning.requirements import source_title_in


class DescribedRecordIdentity(unittest.TestCase):
    def test_only_the_separator_in_a_numbered_word_can_change(self):
        for term, quote in (
            ("Beacon 27", "The Beacon-27 record opens at noon."),
            ("Beacon-27", "The BEACON   27 record closes at dusk."),
            ("Estación 49", "Estación-49: schedule revised."),
            ("Depot 4", "Depot-40 closed. Depot-4, still open."),
            ("Ferry-318", "Ferry 318."),
        ):
            with self.subTest(term=term, quote=quote):
                self.assertTrue(identifier_in(term, quote))
                self.assertFalse(source_title_in(term, quote))

    def test_ordinary_terms_and_multiword_names_use_literal_title_rules(self):
        for term, quote in (
            ("Civic Almanac", "The CIVIC   ALMANAC, revised."),
            ("Farmer’s map", "Read the Farmer's map."),
            ("M-5", "Entry M-5."),
            ("East Ridge 3", "East Ridge-3"),
            ("the brief for sample 3", "the brief for sample-3"),
            ("unusual", "unusually"),
            ("", "This space is empty."),
        ):
            with self.subTest(term=term, quote=quote):
                self.assertEqual(identifier_in(term, quote), source_title_in(term, quote))

    def test_rejects_partial_and_non_record_ids_in_both_directions(self):
        for term, other in (
            ("A 9", "A-9"), ("XT 7", "XT-7"), ("Unit D", "Unit-D"),
            ("Mark 3B", "Mark-3B"), ("Item 0", "Item-0"), ("Item 05", "Item-05"),
            ("Version 4", "Version-4"), ("release 12", "release-12"),
            ("May 17", "May-17"), ("2021 06", "2021-06"), ("2026 3 8", "2026-3-8"),
            ("Core 3.2", "Core-3.2"), ("Core -3", "Core 3"), ("Core −3", "Core-3"),
            ("Core +3", "Core-3"), ("Core 3", "Core -3"), ("Core 3", "Core−3"),
        ):
            with self.subTest(term=term, other=other):
                self.assertFalse(identifier_in(term, other))
                self.assertFalse(identifier_in(other, term))

    def test_partial_numbers_addresses_and_gaps_are_ineligible(self):
        for text in (
            "SuperBeacon-27", "Pre-Beacon-27", "Beacon-27a", "Beacon-27_A", "Beacon-270",
            "Beacon-27.5", "Beacon-27,000", "Beacon-27 000", "Beacon-27/30", "Beacon-27⁄30",
            "Beacon-27-03", "Beacon-27–31", "Beacon-27:40", "Beacon-27°C", "Beacon-27%",
            "https://example.org/books?entry=Beacon-27", "HTTPS://example.org/?label=Beacon-27",
            "Beacon-27+3", "Beacon-27−3", "Beacon. 27", "Beacon […] 27",
        ):
            with self.subTest(text=text):
                self.assertFalse(identifier_in("Beacon 27", text))
                self.assertFalse(identifier_in("Beacon-27", text))

    def test_split_numeric_identifiers_keep_signs_and_quantities_intact(self):
        for text in ("Mast-19", "Mast 19", "Code 19 corrected", "-19, then 19."):
            with self.subTest(text=text):
                self.assertTrue(identifier_in("19", text))
        for text in ("-19", "−19", "+19", "0.19", "19 000", "19,200", "19/20", "47/19",
                     "19.4", "A-19", "June-19", "2006-19", "19:55", "https://example.org/19"):
            with self.subTest(text=text):
                self.assertFalse(identifier_in("19", text))
        self.assertTrue(identifier_in("-19", "The temperature was -19 degrees."))
        self.assertFalse(identifier_in("-19", "The temperature was -19.5 degrees."))
