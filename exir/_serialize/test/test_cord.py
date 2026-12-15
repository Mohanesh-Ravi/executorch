# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import io
import os
import tempfile
import unittest
from functools import partial
from typing import IO
from unittest.mock import patch

from executorch.exir._serialize._cord import Cord, FileBackedData


class TestCord(unittest.TestCase):
    def test_cord_init(self) -> None:
        cord_empty = Cord()
        self.assertEqual(0, len(cord_empty))

        cord = Cord(b"HelloWorld")
        self.assertEqual(10, len(cord))
        self.assertEqual(b"HelloWorld", bytes(cord))

        cord2 = Cord(cord)
        self.assertEqual(10, len(cord2))
        self.assertEqual(b"HelloWorld", bytes(cord))

        # Confirm no copies were made.
        self.assertEqual(id(cord._buffers[0]), id(cord2._buffers[0]))

    def test_cord_append(self) -> None:
        cord = Cord()
        cord.append(b"Hello")
        self.assertEqual(5, len(cord))
        self.assertEqual(b"Hello", bytes(cord))

        cord.append(b"World")
        self.assertEqual(10, len(cord))
        self.assertEqual(b"HelloWorld", bytes(cord))

    def test_cord_append_cord(self) -> None:
        cord = Cord()
        cord.append(b"Hello")
        cord.append((b"World"))

        cord2 = Cord()
        cord2.append(b"Prefix")
        cord2.append(cord)

        self.assertEqual(16, len(cord2))
        self.assertEqual(b"PrefixHelloWorld", bytes(cord2))

        # Confirm that no copies were made when appending a Cord.
        self.assertEqual(id(cord2._buffers[1]), id(cord._buffers[0]))
        self.assertEqual(id(cord2._buffers[2]), id(cord._buffers[1]))

    def test_cord_write_to_file(self) -> None:
        cord = Cord()
        cord.append(b"Hello")
        cord.append(b"World")

        outfile = io.BytesIO()
        cord.write_to_file(outfile)
        self.assertEqual(b"HelloWorld", outfile.getvalue())

    def test_file_backed_data(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source_path = os.path.join(directory, "source.bin")
            with open(source_path, "wb") as f:
                f.write(b"FileBacked")

            with FileBackedData.move_from(source_path) as data:
                self.assertFalse(os.path.exists(source_path))
                self.assertEqual(10, len(data))

                cord = Cord(b"Prefix")
                cord.append(data)
                outfile = io.BytesIO()
                cord.write_to_file(outfile)
                self.assertEqual(b"PrefixFileBacked", outfile.getvalue())
                self.assertEqual(b"PrefixFileBacked", bytes(cord))

            self.assertEqual([], os.listdir(directory))

    def test_read_raises_once_the_file_changed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "data")
            with open(path, "wb") as f:
                f.write(b"FileBacked")
            data = FileBackedData(path)
            out = io.BytesIO()
            reads = {
                "to_bytes": data.to_bytes,
                "sha256": data.sha256,
                "prefix": lambda: data.prefix(1),
                "write_to_file": lambda: data.write_to_file(out),
            }
            for size in (0, 20):
                os.truncate(path, size)
                for name, read in reads.items():
                    with self.subTest(size=size, read=name):
                        with self.assertRaises(RuntimeError):
                            read()
            # A file that changed before a read raises before anything is copied.
            self.assertEqual(b"", out.getvalue())

            open_and_check = data._open

            def open_then_resize(size: int) -> IO[bytes]:
                f = open_and_check()
                os.truncate(path, size)
                return f

            for size in (0, 20):
                for name, read in reads.items():
                    with open(path, "wb") as f:
                        f.write(b"FileBacked")
                    with self.subTest(size_while_read=size, read=name):
                        with patch.object(
                            data, "_open", partial(open_then_resize, size)
                        ):
                            with self.assertRaises(RuntimeError):
                                read()

            with open(path, "wb") as f:
                f.write(b"FileBacked")
            data.sha256()
            os.truncate(path, 0)
            with self.subTest(cached="sha256"):
                with self.assertRaises(RuntimeError):
                    data.sha256()

            # A file of the same size put at the path is another file.
            with open(f"{path}.new", "wb") as f:
                f.write(b"Replaced!!")
            os.replace(f"{path}.new", path)
            for name, read in reads.items():
                with self.subTest(replaced=name):
                    with self.assertRaises(RuntimeError):
                        read()
