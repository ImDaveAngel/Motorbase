import io
import tempfile
import unittest
from pathlib import Path

from PIL import Image

import app


class EditedGalleryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.photo_dir = self.root / "photos"
        self.photo_dir.mkdir()
        self.edit_dir = self.root / "working-edits"
        self.original = self.photo_dir / "ride.jpg"
        self.edited = self.photo_dir / "ride_Edited.jpg"
        Image.new("RGB", (16, 12), (20, 20, 20)).save(self.original, quality=100)
        Image.new("RGB", (16, 12), (210, 40, 30)).save(self.edited, quality=100)

        self.old_photo_dir = app.PHOTO_DIR
        self.old_edit_dir = app.EDIT_DIR
        self.old_settings_file = app.SETTINGS_FILE
        self.old_settings = app._settings
        self.old_photos = app.photos
        app.PHOTO_DIR = self.photo_dir
        app.EDIT_DIR = self.edit_dir
        app.SETTINGS_FILE = self.root / "settings.json"
        app._settings = {"created": [str(self.edited)]}
        app.photos = []
        app.scan()
        self.client = app.app.test_client()

    def tearDown(self):
        app.PHOTO_DIR = self.old_photo_dir
        app.EDIT_DIR = self.old_edit_dir
        app.SETTINGS_FILE = self.old_settings_file
        app._settings = self.old_settings
        app.photos = self.old_photos
        self.temp.cleanup()

    def test_gallery_lists_original_and_edited_copy_separately(self):
        response = self.client.get("/api/photos")
        self.assertEqual(response.status_code, 200)
        items = response.get_json()["photos"]
        self.assertEqual([item["name"] for item in items], ["ride.jpg", "ride_Edited.jpg"])
        self.assertEqual([item["viewType"] for item in items], ["original", "edited"])
        self.assertEqual([item["isBW"] for item in items], [True, False])

    def test_refresh_sorts_originals_and_edited_copies_by_filename(self):
        additions = [
            ("ride.x.jpg", (30, 30, 30)),
            ("second.jpg", (30, 30, 30)),
            ("second_Edited.jpg", (190, 40, 30)),
        ]
        for name, colour in additions:
            Image.new("RGB", (16, 12), colour).save(self.photo_dir / name, quality=100)
        app._settings["created"].extend(str(self.photo_dir / name) for name, _ in additions if "_Edited" in name)

        app.scan()

        keys = [app._natkey(photo.path) for photo in app.photos]
        self.assertEqual(keys, sorted(keys))
        names = [item["name"] for item in self.client.get("/api/photos").get_json()["photos"]]
        self.assertIn("ride_Edited.jpg", names)
        self.assertIn("second_Edited.jpg", names)

    def test_original_and_edited_cards_serve_their_own_image_contents(self):
        original = self.client.get("/thumb/0").data
        edited = self.client.get("/thumb/1").data
        with Image.open(io.BytesIO(original)) as im:
            original_pixel = im.convert("RGB").getpixel((8, 6))
        with Image.open(io.BytesIO(edited)) as im:
            edited_pixel = im.convert("RGB").getpixel((8, 6))
        self.assertLess(max(original_pixel) - min(original_pixel), 4)
        self.assertGreater(edited_pixel[0], edited_pixel[1] * 2)
        self.assertGreater(edited_pixel[0], original_pixel[0] + 100)

    def test_new_edit_adds_separate_gallery_entry_without_changing_original(self):
        self.edited.unlink()
        app._settings = {"created": []}
        app.scan()
        self.assertEqual(len(self.client.get("/api/photos").get_json()["photos"]), 1)
        original_bytes = self.original.read_bytes()

        response = self.client.post("/api/photos/0/fh")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.original.read_bytes(), original_bytes)
        self.assertTrue(self.edited.is_file())
        items = self.client.get("/api/photos").get_json()["photos"]
        self.assertEqual([item["name"] for item in items], ["ride.jpg", "ride_Edited.jpg"])
        self.assertEqual([item["viewType"] for item in items], ["original", "edited"])

    def test_revert_removes_the_edited_gallery_entry_and_file(self):
        self.edited.unlink()
        app._settings = {"created": []}
        self.client.post("/api/photos/0/fh")

        response = self.client.post("/api/photos/0/revert")

        self.assertEqual(response.status_code, 200)
        self.assertFalse(self.edited.exists())
        items = self.client.get("/api/photos").get_json()["photos"]
        self.assertEqual([item["name"] for item in items], ["ride.jpg"])

    def test_deleting_edited_copy_keeps_original_and_removes_only_copy(self):
        response = self.client.post("/api/photos/1/delete", json={})

        self.assertEqual(response.status_code, 200)
        self.assertTrue(self.original.exists())
        self.assertFalse(self.edited.exists())
        items = self.client.get("/api/photos").get_json()["photos"]
        self.assertEqual([item["name"] for item in items], ["ride.jpg"])

    def test_edit_action_on_edited_copy_updates_its_source_copy(self):
        original_bytes = self.original.read_bytes()
        edited_bytes = self.edited.read_bytes()

        response = self.client.post("/api/photos/1/fh")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.original.read_bytes(), original_bytes)
        self.assertNotEqual(self.edited.read_bytes(), edited_bytes)
        self.assertEqual(response.get_json()["photo"]["id"], 0)
        self.assertEqual(response.get_json()["photo"]["savedName"], "ride_Edited.jpg")
        items = self.client.get("/api/photos").get_json()["photos"]
        self.assertEqual([item["viewType"] for item in items], ["original", "edited"])
        self.assertEqual(items[1]["ver"], items[0]["ver"])


if __name__ == "__main__":
    unittest.main()
