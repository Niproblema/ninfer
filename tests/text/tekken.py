"""Exercise rank-based byte merges, right-aligned numbers and special-token handling."""

import base64
import json
from pathlib import Path
import subprocess
import sys
import tempfile

PATTERN = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"


def main(probe):
    tokens = [bytes([i]) for i in range(256)]
    tokens += [b"ab", b"bc", b"12", b"123", b"23", b"234", b"567", b"it", b"it's", b"'s"]
    data = {
        "config": {
            "version": "v15",
            "pattern": PATTERN,
            "default_num_special_tokens": 1,
            "default_vocab_size": len(tokens) + 1,
            "num_vocab_tokens": len(tokens) + 1,
        },
        "special_tokens": [{"rank": 0, "token_str": "[X]", "is_control": True}],
        "vocab": [
            {"rank": i, "token_bytes": base64.b64encode(b).decode()}
            for i, b in enumerate(tokens)
        ],
    }
    cases = [
        ("abc", [257, 100]),
        ("1234567", [50, 262, 263]),
        ("it's", [264, 266]),
        ("é", [196, 170]),
        ("[X]ab", [0, 257]),
    ]
    temp = Path(__file__).resolve().parents[2] / ".agent-tmp" / "tekken"
    temp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temp) as root:
        path = Path(root) / "tekken.json"
        path.write_text(json.dumps(data))
        command = [probe, root, "--tekken"]
        rows = [dict(text=text, limits=[1]) for text, _ in cases]
        rows.append(dict(text="[X]", parse_added_tokens=False))
        result = subprocess.run(
            command, input="".join(json.dumps(row) + "\n" for row in rows),
            capture_output=True, text=True, check=True,
        )
        actual = [json.loads(row) for row in result.stdout.splitlines()]
        assert actual[-1]["ids"] == [92, 89, 94]
        assert actual[-2]["skip_special"] == "ab"
        for (text, ids), row in zip(cases, actual[:-1], strict=True):
            assert row["ids"] == ids and row["decoded"] == text, row
            assert row["limited"] == [ids[:1]]
        data["vocab"][0]["token_bytes"] = "AB=="
        path.write_text(json.dumps(data))
        assert subprocess.run(command, input=b"", capture_output=True).returncode != 0


if __name__ == "__main__":
    main(sys.argv[1])
