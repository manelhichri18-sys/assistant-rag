"""Tests locaux des étapes déterministes, sans réseau ni clé API."""

import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from io import BytesIO

from src.chunker import split_sections
from src.config import DATA_DIR
from src.generator import call_llm
from src.loader import load_documents


class PipelineTest(unittest.TestCase):
    def test_loader_conserve_document_et_sections_numerotees(self) -> None:
        sections = load_documents(DATA_DIR)
        self.assertEqual(len({section.document for section in sections}), 4)
        self.assertTrue(
            any(section.section.startswith("Section 2.1") for section in sections)
        )
        self.assertTrue(
            any("cinq jours ouvrés" in section.text for section in sections)
        )

    def test_chunker_applique_taille_chevauchement_et_metadonnees(self) -> None:
        section = next(
            item for item in load_documents(DATA_DIR) if len(item.text.split()) > 40
        )
        chunks = split_sections([section], chunk_size=20, chunk_overlap=5)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk.text.split()) <= 20 for chunk in chunks))
        self.assertEqual(chunks[0].document, section.document)
        self.assertEqual(chunks[0].section, section.section)
        self.assertEqual(
            [chunk.chunk_number for chunk in chunks],
            list(range(1, len(chunks) + 1)),
        )
        self.assertEqual(
            chunks[0].text.split()[-5:],
            chunks[1].text.split()[:5],
        )

    def test_chunker_refuse_des_parametres_invalides(self) -> None:
        section = load_documents(DATA_DIR)[0]
        with self.assertRaises(ValueError):
            split_sections([section], chunk_size=10, chunk_overlap=10)

    def test_erreur_api_affiche_le_detail_sans_afficher_la_cle(self) -> None:
        erreur = HTTPError(
            "https://example.invalid",
            503,
            "Service Unavailable",
            {},
            BytesIO(b'{"error":{"message":"Service temporairement surcharge"}}'),
        )
        with patch("src.generator.urlopen", side_effect=erreur):
            with patch.dict(
                "os.environ",
                {
                    "OPENAI_API_KEY": "cle-de-test",
                    "OPENAI_BASE_URL": "https://example.invalid/v1",
                },
            ):
                with self.assertRaisesRegex(
                RuntimeError,
                r"HTTP 503\) : Service temporairement surcharge",
                ) as contexte:
                    call_llm("systeme", "question")
        self.assertNotIn("cle-de-test", str(contexte.exception))


if __name__ == "__main__":
    unittest.main()
