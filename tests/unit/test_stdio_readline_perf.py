"""Tests for O(1)-amortized nonblocking stdin framing and cancellation safety."""

from __future__ import annotations

import asyncio
import io
import os
import tempfile
from pathlib import Path

import pytest

from lean_lsp_mcp import stdio

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX nonblocking I/O")


@pytest.mark.asyncio
async def test_buffered_compaction_preserves_lines_and_fragmented_utf8(
    tmp_path: Path,
) -> None:
    """Reading past the 64 KiB compaction threshold preserves all bytes and UTF-8."""
    payload_path = tmp_path / "burst.jsonl"
    long_line = (
        '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"x":"'
        + ("∀" * 1000)
        + '"}}\n'
    )
    short_lines = [f'{{"jsonrpc":"2.0","id":{i}}}\n' for i in range(2500)]
    expected = [long_line, long_line, *short_lines, "tail-without-newline-∀"]
    payload_path.write_bytes("".join(expected).encode("utf-8"))

    with payload_path.open("r", encoding="utf-8") as stream:
        reader = stdio._NonblockingStdin(stream)
        got = []
        while line := await reader.readline():
            got.append(line)

    assert got == expected
    assert reader._offset == 0
    assert len(reader._pending) == 0


@pytest.mark.asyncio
async def test_pipe_compaction_with_incremental_producer_and_cancel() -> None:
    """Pipelined writes exceeding 64 KiB plus mid-stream cancellation lose zero lines."""
    reader_fd, writer_fd = os.pipe()
    os.set_blocking(reader_fd, False)
    os.set_blocking(writer_fd, False)

    total_lines = 4000
    expected = [
        f'{{"jsonrpc":"2.0","id":{i},"method":"ping","params":{{"n":"αβγ"}}}}\n'
        for i in range(total_lines)
    ]
    payload = "".join(expected).encode("utf-8")

    with os.fdopen(reader_fd, "rb", closefd=False) as wire:
        text = stdio.sdk_stdio._UnownedTextWrapper(wire, encoding="utf-8")
        try:
            reader = stdio._NonblockingStdin(text)
            received: list[str] = []
            write_offset = 0

            while len(received) < total_lines:
                if write_offset < len(payload):
                    try:
                        written = os.write(writer_fd, payload[write_offset:])
                        write_offset += written
                    except BlockingIOError:
                        await asyncio.sleep(0)

                line = await reader.readline()
                if line:
                    received.append(line)

            # Now buffer is drained and pipe is still open; cancel a blocked read.
            blocked_read = asyncio.create_task(reader.readline())
            await asyncio.sleep(0)
            blocked_read.cancel()
            with pytest.raises(asyncio.CancelledError):
                await blocked_read

            # A subsequent read must still consume new bytes cleanly.
            os.write(writer_fd, b'{"after":"cancel"}\n')
            assert await reader.readline() == '{"after":"cancel"}\n'
            assert received == expected
            assert reader._offset == 0
            assert len(reader._pending) == 0
        finally:
            text.close()
            os.close(reader_fd)
            os.close(writer_fd)


@pytest.mark.asyncio
async def test_regular_file_pipelined_lines_throughput_and_eof() -> None:
    """Large bursts of buffered lines decode accurately without quadratic stalls."""
    count = 5000
    with tempfile.TemporaryFile() as tmp:
        lines = [
            f'{{"jsonrpc":"2.0","id":{i},"method":"tools/list"}}\n'
            for i in range(count)
        ]
        tmp.write("".join(lines).encode("utf-8"))
        tmp.flush()
        tmp.seek(0)
        with os.fdopen(os.dup(tmp.fileno()), "r", encoding="utf-8") as stream:
            reader = stdio._NonblockingStdin(stream)
            read_lines = []
            while line := await reader.readline():
                read_lines.append(line)
            assert read_lines == lines
            assert await reader.readline() == ""


@pytest.mark.asyncio
async def test_eof_without_trailing_newline_after_offset_advance() -> None:
    """A line without newline at EOF decodes cleanly after prior offset advances."""
    with tempfile.TemporaryFile() as tmp:
        tmp.write(b"first\nsecond\nfinal_no_nl")
        tmp.flush()
        tmp.seek(0)
        with io.FileIO(tmp.fileno(), mode="r", closefd=False) as raw:
            buffered = io.BufferedReader(raw)
            with io.TextIOWrapper(buffered, encoding="utf-8") as stream:
                reader = stdio._NonblockingStdin(stream)
                assert await reader.readline() == "first\n"
                assert await reader.readline() == "second\n"
                assert await reader.readline() == "final_no_nl"
                assert await reader.readline() == ""
