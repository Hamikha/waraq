import hashlib
import io
import json
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw

from waraq import Reader, cli, files, prepare, read_file, score


class Fake(Reader):
    def __init__(self):
        super().__init__(sys.executable, "model", "projector")
        self.command = [sys.executable, str(Path(__file__).with_name("server.py"))]


def picture(width=300, height=60):
    image = Image.new("RGB", (width, height), "white")
    ImageDraw.Draw(image).rectangle((20, 20, width - 20, height - 20), fill="black")
    return image


class Output(io.StringIO):
    def reconfigure(self, **_):
        pass


def call(main, *arguments):
    out, err = Output(), Output()
    with mock.patch.object(sys, "argv", ["program", *map(str, arguments)]), redirect_stdout(out), redirect_stderr(err):
        code = main()
    return code, out.getvalue(), err.getvalue()


class Package(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_prepare(self):
        for size in ((300, 60), (31, 400), (2400, 3300), (5000, 12)):
            width, height = prepare(picture(*size) if min(size) > 45 else Image.new("RGB", size, "white")).size
            self.assertEqual((width % 32, height % 32), (0, 0))
            self.assertGreaterEqual(width * height, 65_536)

    def test_rotation(self):
        path = self.root / "phone.jpg"
        exif = Image.Exif()
        exif[274] = 6
        picture().save(path, exif=exif)
        reader = mock.Mock()
        read_file(reader, path)
        self.assertEqual(reader.read.call_args.args[0].size, (60, 300))

    def test_command(self):
        pages = self.root / "pages"
        (pages / "b").mkdir(parents=True)
        picture().save(pages / "a.png")
        picture().save(pages / "b" / "a.png")
        (pages / "broken.png").write_bytes(b"no image")
        with mock.patch.object(cli, "load", lambda *_: Fake()):
            code, out, _ = call(cli.main, pages / "a.png")
            self.assertEqual((code, out), (0, "یہ اردو ہے ۱۲\n"))
            code, _, err = call(cli.main, pages, "--out", self.root / "out")
            self.assertEqual(code, 1)
            self.assertIn("broken.png", err)
            code, out, _ = call(cli.main, pages / "a.png", "--json")
        self.assertEqual((self.root / "out" / "b" / "a.png.txt").read_text(encoding="utf-8"), "یہ اردو ہے ۱۲\n")
        self.assertFalse((self.root / "out" / "broken.png.txt").exists())
        self.assertEqual(json.loads(out)["text"], "یہ اردو ہے ۱۲")

    def test_same_names(self):
        pages = [(Path("x/a.png"), Path("a.png")), (Path("y/a.png"), Path("a.png"))]
        self.assertRaises(SystemExit, cli.targets, pages, self.root)

    def test_score(self):
        picture().save(self.root / "a.png")
        labels = self.root / "labels.jsonl"
        labels.write_text(json.dumps({"image": "a.png", "text": "يه اردو ہے ۱۳"}), encoding="utf-8")
        with mock.patch.object(cli, "load", lambda *_: Fake()):
            _, out, _ = call(score.main, labels, "--save", self.root / "read.jsonl")
        self.assertEqual(out, "1 images, CER 7.69%, WER 25.00%\n")
        self.assertTrue((self.root / "read.jsonl").is_file())

    def test_download(self):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as bundle:
            bundle.writestr("bin/llama-server.exe", b"server")
        body = data.getvalue()
        response = mock.MagicMock()
        response.__enter__.return_value = response
        response.iter_content.side_effect = lambda _: iter([body])
        good = {"tools.zip": hashlib.sha256(body).hexdigest()}
        with (mock.patch.object(files.requests, "get", return_value=response) as get,
              mock.patch.dict(files.os.environ, WARAQ_HOME=str(self.root)), redirect_stderr(io.StringIO())):
            with mock.patch.object(files, "WINDOWS_CUDA", {"tools.zip": "0" * 64}):
                self.assertRaises(RuntimeError, files.windows_server)
            with mock.patch.object(files, "WINDOWS_CUDA", good):
                self.assertEqual(files.windows_server().read_bytes(), b"server")
                files.windows_server()
        self.assertEqual(get.call_count, 2)

    def test_missing_server(self):
        with (mock.patch.object(files.shutil, "which", return_value=None),
              mock.patch.dict(files.os.environ, LLAMA_SERVER="")):
            self.assertRaises(FileNotFoundError, files.find_server)
            self.assertRaises(FileNotFoundError, files.find_server, "nowhere")


if __name__ == "__main__":
    unittest.main()
