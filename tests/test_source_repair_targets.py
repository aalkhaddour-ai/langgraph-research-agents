"""Tell the planner what can be fixed without repeating unsupported labels."""

import unittest
from unittest.mock import patch

from gaia_agent.agents.planning.contracts import SourceMention
from gaia_agent.agents.planning.requirements import source_repair_targets
from gaia_agent.benchmark.course import Task
from gaia_agent.memory import WorkingMemory
from tests import test_director_workflows as workflow


CLAUSE = "Consult the reservoir release logs"
QUESTION = f"{CLAUSE} for Station 214 in the West region. Which gate opened?"


def record(*qualifiers, key="214", publisher=None):
    return dict(name=None, role="required_reading", task_quote=CLAUSE,
                records=[dict(key=key, qualifiers=list(qualifiers), publisher=publisher)])


class SourceRepairTargets(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    def test_retry_shows_the_supported_terms_and_only_the_names_of_bad_fields(self):
        for agent_class in workflow.AGENTS:
            with self.subTest(agent=agent_class.__name__), patch(
                    "gaia_agent.tools.sources.fetch_url",
                    return_value=(b"Station 214, West region. Gate B opened.", "log.txt", "text/plain")) as fetch:
                self.requests.clear()
                invalid, valid = workflow.plan(), workflow.plan()
                invalid["outcome"]["source_mentions"] = [record("Station", "West Station Authority")]
                valid["outcome"]["source_mentions"] = [record("Station", "West")]
                self.replies = [
                    invalid, valid, workflow.read("https://example.org/stations.txt"),
                    workflow.action("evaluate", text="B", source_matches=[
                        dict(source=CLAUSE, evidence_id="e1", identity_quote="Station 214, West region.")]),
                    dict(decision="keep", answer="B", basis="The log confirms the gate."),
                ]
                prediction = agent_class(self.client, max_calls=5)(Task("sluice", QUESTION))
                self.assertEqual(prediction.answer, "B")
                self.assertFalse(self.replies)
                self.assertEqual(fetch.call_count, 1)
                self.assertEqual([name for name, _ in self.requests].count("Plan"), 2)
                self.assertEqual(self.requests[1][1]["source_repairs"],
                                 [dict(task_quote=CLAUSE, invalid_fields=["qualifiers"], key="214",
                                       qualifiers=["Station"])])
                self.assertNotIn("West Station Authority", str(self.requests[1:]))
                self.assertNotIn("source_repairs", self.requests[0][1])
                self.assertNotIn("source_repairs", self.requests[-1][1])

    def test_invalid_key_or_publisher_is_not_taken_from_a_different_input(self):
        state = dict(question=QUESTION, memory=WorkingMemory(),
                     attachments=[dict(id="f", instructions="Station 519 is managed by Cascades Works.")])
        attempt = SourceMention.model_validate(record("Station", key="519", publisher="Cascades Works"))
        self.assertEqual(source_repair_targets(state, [attempt]),
                         [dict(task_quote=CLAUSE, invalid_fields=["key", "publisher"], qualifiers=["Station"])])
        for alternative in (dict(role="optional_lead"), dict(task_quote="Read a different log")):
            self.assertFalse(source_repair_targets(state, [attempt.model_copy(update=alternative)]))
        good = SourceMention.model_validate(record("Station", "West"))
        self.assertFalse(source_repair_targets(state, [good]))

    def test_repeated_bad_identifier_exhausts_only_one_repair_and_never_uses_a_guess(self):
        for cls in workflow.AGENTS:
            with self.subTest(agent=cls.__name__):
                self.requests.clear()
                invalid = workflow.plan()
                invalid["outcome"]["source_mentions"] = [record("West", key="520")]
                self.replies = [invalid, invalid]
                result = cls(self.client, max_calls=6)(Task("sluice", QUESTION))
                self.assertEqual([name for name, _ in self.requests], ["Plan", "Plan"])
                self.assertEqual(result.metadata["status"], "unresolved")
                self.assertEqual(result.answer, "")
                self.assertNotIn("520", str(self.requests[1][1]["source_repairs"]))

    def test_removing_the_whole_required_record_is_not_a_repair_for_one_bad_qualifier(self):
        broken = workflow.plan()
        broken["outcome"]["source_mentions"] = [record("Fabricated Office")]
        for cls in workflow.AGENTS:
            for clauses in ([], [record("Station") | {"role": "optional_lead"}], [record("Station", key="West")]):
                with self.subTest(agent=cls.__name__, clauses=clauses):
                    self.requests.clear()
                    dropped = workflow.plan()
                    dropped["outcome"]["source_mentions"] = clauses
                    self.replies = [broken, dropped, workflow.action("evaluate", text="D"),
                                    dict(decision="keep", answer="D")]
                    result = cls(self.client, max_calls=5)(Task("sluice", QUESTION))
                    self.assertEqual(result.answer, "")
                    self.assertEqual(result.metadata["status"], "unresolved")
                    self.assertEqual([name for name, _ in self.requests], ["Plan", "Plan"])

    def test_correcting_an_invented_key_can_recover_the_actual_record(self):
        broken, corrected = workflow.plan(), workflow.plan()
        broken["outcome"]["source_mentions"] = [record("Station", key="333")]
        corrected["outcome"]["source_mentions"] = [record("Station")]
        for cls in workflow.AGENTS:
            with self.subTest(agent=cls.__name__), patch(
                    "gaia_agent.tools.sources.fetch_url",
                    return_value=(b"Station 214 gate C opened at noon.", "log.txt", "text/plain")):
                self.requests.clear()
                self.replies = [
                    broken, corrected, workflow.read("https://example.org/stations.txt"),
                    workflow.action("evaluate", text="C", source_matches=[
                        dict(source=CLAUSE, evidence_id="e1", identity_quote="Station 214")]),
                ]
                result = cls(self.client, max_calls=5, answer_mode="direct")(Task("reservoir", QUESTION))
                self.assertEqual(result.answer, "C")
                self.assertFalse(self.replies)
                self.assertEqual(self.requests[1][1]["source_repairs"],
                                 [dict(task_quote=CLAUSE, invalid_fields=["key"], qualifiers=["Station"])])


class PreserveCallerRequirements(unittest.TestCase):
    setUp = workflow.DirectorTests.setUp
    deliver = workflow.DirectorTests.deliver

    clause = "Consult the campus enrollment tables"
    question = f"{clause} for Evening Design in 2022 issued by Alder College. Which hall hosted the class?"
    heading = "Alder College campus enrollment tables, Evening Design 2022"
    entry = dict(key="2022", qualifiers=["Evening", "Design"], publisher="Alder College")

    def proposed(self, *records, role="required_reading"):
        plan = workflow.plan()
        plan["outcome"]["source_mentions"] = [
            dict(name=None, task_quote=self.clause, role=role, records=list(records))]
        return plan

    def test_bad_field_cannot_erase_the_source_or_its_other_identifiers(self):
        unknown = self.proposed(dict(key="Imaginary", qualifiers=[]))
        bad_key = self.proposed(dict(self.entry, key="1777"))
        bad_term = self.proposed(dict(self.entry, qualifiers=["Evening", "Design", "Invented Option"]))
        for cls in workflow.AGENTS:
            for initial, repair in (
                (unknown, workflow.plan()),
                (bad_key, workflow.plan()),
                (bad_key, self.proposed(self.entry, role="optional_lead")),
                (bad_key, self.proposed()),
                (bad_term, self.proposed(dict(self.entry, publisher=None))),
                (bad_term, self.proposed(dict(self.entry, qualifiers=["Design"]))),
                (bad_term, self.proposed(dict(self.entry, qualifiers=["Design"]),
                                         dict(self.entry, qualifiers=["Evening"]))),
            ):
                with self.subTest(agent=cls.__name__, repair=repair):
                    self.requests.clear()
                    self.replies = [initial, repair]
                    result = cls(self.client, max_calls=5)(Task("enrollment", self.question))
                    self.assertEqual((result.answer, result.metadata["status"]), ("", "unresolved"))
                    self.assertEqual([name for name, _ in self.requests], ["Plan", "Plan"])
                    target, = self.requests[1][1]["source_repairs"]
                    self.assertNotIn("1777", str(target))
                    self.assertNotIn("Invented Option", str(target))
                    self.assertNotIn("Imaginary", str(target))
                    if initial is not unknown:
                        self.assertEqual(target["qualifiers"], ["Evening", "Design"])
                        self.assertEqual(target["publisher"], "Alder College")

    def test_unsupported_terms_can_be_replaced_or_removed_while_the_real_record_survives(self):
        unsupported = dict(self.entry, publisher="Invented Option")
        for cls in workflow.AGENTS:
            for initial, repair in (
                (dict(self.entry, key="1777"), self.proposed(self.entry)),
                (dict(self.entry, key="1777"), self.proposed(
                    dict(self.entry, key="Design", qualifiers=["2022", "Evening"]))),
                (dict(self.entry, qualifiers=["Design", "Invented Option"]), self.proposed(self.entry)),
                (dict(self.entry, qualifiers=["Evening", "Design", "Invented Option"]), self.proposed(self.entry)),
                (unsupported, self.proposed(self.entry)),
            ):
                with self.subTest(agent=cls.__name__, initial=initial, repair=repair):
                    self.requests.clear()
                    self.replies = [
                        self.proposed(initial), repair, workflow.read("https://example.org/campus.txt"),
                        workflow.action("evaluate", text="Elm", source_matches=[
                            dict(source=self.clause, evidence_id="e1", identity_quote=self.heading)]),
                        dict(decision="keep", answer="Elm", basis="The schedule names the hall."),
                    ]
                    with patch("gaia_agent.tools.sources.fetch_url", return_value=(
                            (self.heading + ". Venue: Elm.").encode(), "campus.txt", "text/plain")):
                        result = cls(self.client, max_calls=5)(Task("hall", self.question))
                    self.assertEqual(result.answer, "Elm")
                    self.assertEqual([name for name, _ in self.requests].count("Plan"), 2)
                    self.assertFalse(self.replies)

    def test_source_can_survive_without_an_invented_identifier(self):
        task = Task("campus", self.clause + ". Which hall hosted the class?")
        invalid = self.proposed(dict(key="Imaginary", qualifiers=[]))
        for cls in workflow.AGENTS:
            for title in (None, "campus enrollment tables"):
                with self.subTest(agent=cls.__name__, title=title), patch(
                        "gaia_agent.tools.sources.fetch_url", return_value=(
                            b"Campus enrollment tables. Venue: Elm.", "campus.txt", "text/plain")):
                    self.requests.clear()
                    corrected = self.proposed()
                    corrected["outcome"]["source_mentions"][0]["name"] = title
                    self.replies = [
                        invalid, corrected, workflow.read("https://example.org/campus.txt"),
                        workflow.action("evaluate", text="Elm", source_matches=[
                            dict(source=title or self.clause, evidence_id="e1",
                                 identity_quote="Campus enrollment tables")])]
                    result = cls(self.client, max_calls=5, answer_mode="direct")(task)
                    self.assertEqual(result.answer, "Elm")
                    self.assertFalse(self.replies)

    def test_invented_issuer_can_be_removed_if_no_publisher_is_required(self):
        task = Task("gate", QUESTION)
        first, corrected = workflow.plan(), workflow.plan()
        first["outcome"]["source_mentions"] = [record("Station", "West", publisher="Invented Option")]
        corrected["outcome"]["source_mentions"] = [record("West", "Station") | {"task_quote": f"‘{CLAUSE}’"}]
        for cls in workflow.AGENTS:
            with self.subTest(agent=cls.__name__), patch(
                    "gaia_agent.tools.sources.fetch_url",
                    return_value=(b"West Station 214, gate Q", "gate.txt", "text/plain")):
                self.requests.clear()
                self.replies = [
                    first, corrected, workflow.read("https://example.org/gate.txt"),
                    workflow.action("evaluate", text="Q", source_matches=[
                        dict(source=CLAUSE, evidence_id="e1", identity_quote="West Station 214")])]
                result = cls(self.client, max_calls=5, answer_mode="direct")(task)
                self.assertEqual(result.answer, "Q")
                self.assertNotIn("Invented Option", str(self.requests[1:]))
