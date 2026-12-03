"""Unit and isolated end-to-end tests for high-precision EEBO-TCP literary admission."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from dataset_sources.tcp_literary import classify_eebo_p5
from dataset_sources.worker import connect, enqueue, load_config, process_record


def _write_tei(path: Path, title: str, terms: list[str], body: str, lang: str = "eng") -> tuple[str, int]:
    term_xml = "".join(f"<term>{t}</term>" for t in terms)
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<TEI xmlns="http://www.tei-c.org/ns/1.0">'
        "<teiHeader><fileDesc>"
        f"<titleStmt><title>{title}</title><author>Test Author</author></titleStmt>"
        "<publicationStmt><availability><p>CC0 1.0 Public Domain Dedication</p></availability></publicationStmt>"
        f"</fileDesc><profileDesc><langUsage><language ident=\"{lang}\">English</language></langUsage>"
        f"<textClass><keywords>{term_xml}</keywords></textClass></profileDesc></teiHeader>"
        f"<text><body>{body}</body></text></TEI>"
    ).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(xml)
    return hashlib.sha256(xml).hexdigest(), len(xml)


class TcpLiteraryTests(unittest.TestCase):
    def _row(self, rel_path: str, digest: str, size: int, tcp_id: str = "A99999") -> dict:
        return {
            "tcp_id": tcp_id,
            "path": rel_path,
            "sha256": digest,
            "bytes": size,
            "commit": "a" * 40,
            "status": "complete",
            "xml_well_formed": True,
            "body_nonempty": True,
            "source_url": f"https://raw.githubusercontent.com/textcreationpartnership/{tcp_id}/{'a'*40}/{tcp_id}.xml",
            "repository_url": f"https://github.com/textcreationpartnership/{tcp_id}",
            "rights_statement": "TCP transcription released for unrestricted reuse; CC0",
            "rights_evidence": "https://textpartnership.net/pages/faq.html",
        }

    def test_admits_stage_play_and_prose_fiction_and_rejects_nonliterary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Stage play with acts, speeches and stage directions
            speeches = "".join(
                f"<sp><speaker>HERO</speaker><stage>Aside.</stage><p>Line {i} of genuine dramatic dialogue spoken on stage.</p></sp>"
                for i in range(12)
            )
            play_body = f"<castList><castItem>Hero</castItem></castList><div type='act'>{speeches}</div><div type='act'>{speeches}</div>"
            p_play = root / "p5/A00001.xml"
            d1, s1 = _write_tei(p_play, "The faithful friend a comedy, acted at the Theatre Royal", [], play_body)
            res1 = classify_eebo_p5(self._row("p5/A00001.xml", d1, s1, "A00001"), repo_root=root)
            self.assertIsNotNone(res1)
            self.assertEqual(res1["worker_category"], "stage_play")

            # 2. Prose fiction novel
            novel_body = "".join(
                f"<p>Chapter {i}: " + ("The traveler crossed the misty bridge at dawn before entering the quiet inn. " * 10) + "</p>"
                for i in range(6)
            )
            p_nov = root / "p5/A00002.xml"
            d2, s2 = _write_tei(p_nov, "The fortunate orphan a novel in two parts", ["English fiction -- Early modern, 1500-1700."], novel_body)
            res2 = classify_eebo_p5(self._row("p5/A00002.xml", d2, s2, "A00002"), repo_root=root)
            self.assertIsNotNone(res2)
            self.assertEqual(res2["worker_category"], "prose_fiction")

            # 3. Polemical dialogue / sermon / criticism must be rejected
            p_pol = root / "p5/A00003.xml"
            d3, s3 = _write_tei(p_pol, "A dialogue betweene a citizen and a divine", ["Political satire, English."], play_body)
            self.assertIsNone(classify_eebo_p5(self._row("p5/A00003.xml", d3, s3, "A00003"), repo_root=root))

            p_crit = root / "p5/A00004.xml"
            d4, s4 = _write_tei(p_crit, "Some observations on the fables of Aesop", ["Aesop's fables -- Criticism, interpretation, etc."], novel_body)
            self.assertIsNone(classify_eebo_p5(self._row("p5/A00004.xml", d4, s4, "A00004"), repo_root=root))

    def test_worker_config_accepts_tcp_eebo_with_sha_and_category(self):
        cfg = load_config()
        self.assertIn("tcp_eebo", cfg["allowed_sources"])
        pol = cfg["allowed_sources"]["tcp_eebo"]
        self.assertTrue(pol["require_manifest_file_sha256"])
        self.assertTrue(pol["require_worker_category"])
        self.assertEqual(pol["allowed_rights_statuses"], ["open_corpus_underlying_review_pending"])

    def test_worker_handles_nested_floating_text_body_and_rejects_sibling_bodies(self):
        from dataset_sources.worker import body_blocks

        nested_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body>'
            '<div type="act"><sp><speaker>A</speaker><p>Opening line.</p></sp>'
            '<q><floatingText><body><p>Embedded letter inside the play.</p></body></floatingText></q>'
            '</div></body></text></TEI>'
        ).encode("utf-8")
        row = {"source_id": "tcp_eebo", "format": "tei_source_span", "kind": "stage_play"}
        blocks = body_blocks(nested_xml, row)
        texts = " ".join(b["text"] for b in blocks)
        self.assertIn("Opening line.", texts)
        self.assertIn("Embedded letter inside the play.", texts)

        multi_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><group>'
            '<text><body><p>Work one.</p></body></text>'
            '<text><body><p>Work two.</p></body></text>'
            '</group></text></TEI>'
        ).encode("utf-8")
        with self.assertRaisesRegex(ValueError, "exactly_one_body_required"):
            body_blocks(multi_xml, row)


if __name__ == "__main__":
    unittest.main()
