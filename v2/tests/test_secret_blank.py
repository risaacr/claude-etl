"""secret_blank: values and shapes are blanked same-length; plain words, ids and hashes are not. All values made up."""

import json
import os
import subprocess
import sys
from pathlib import Path

from v2 import secret_blank as sb
from v2.parser import parse_conversation

TOOL = Path(sb.__file__)
os.environ["SECRET_BLANK_TASKS"] = "/nonexistent/*"   # never the real task outputs
PW = 'Made/Up"Pass word#1'                     # needs JSON and URL escaping
KEY = "f0e1d2c3b4a5968778695a4b3c2d1e0f"        # hex, but it IS a key by name
# built by concatenation so no scanner (GitHub push protection, this tool) sees a token in this file
FAKES = ["ya29." + "a0Bb" * 10, "1//0" + "c1Dd" * 10, "GOCSPX-" + "e2Ff" * 7,
         "sk-" + "proj-" + "g3Hh" * 12, "gho_" + "i4Jj" * 9, "ghp_" + "k5Ll" * 9, "xoxb-" + "1234567890-mnOPqrstuv"]
PEM = "-----BEGIN PRIVATE " + "KEY-----\n" + ("QUJD" * 16 + "\n") * 3 + "-----END PRIVATE KEY-----\n"
PLAIN = ("task-orchestration-settings-for-the-night-run disk-usage-report-2026-12-24 sk-learn-is-a-library "
         "3f786850e387550fdab836ed7e6dc881de23001b 9b2c1f0e-1111-2222-3333-444455556666 ghp_ ya29. 1//0 "
         "QUJD1//0" + "e" * 30 + " -----BEGIN PRIVATE KEY----- is the header LongNotSecretName https://example.com/token")


def home(tmp_path):
    (tmp_path / ".demo-env").write_text(
        f"export DB_PASSWORD='{PW}'\nSERVICE_API_KEY={KEY}\nACCESS_KEY_ID=LongNotSecretName\n"
        "TOKEN_URI=https://example.com/token\nAPP_TOKEN=short\nEMPTY_TOKEN=\nHOSTNAME=disk-usage-report-2026-12-24\n")
    return tmp_path


def line(text):
    return json.dumps({"type": "user", "sessionId": "s1", "uuid": "u1", "message": {"role": "user", "content": text}})


def test_values_and_shapes_blank_same_length_plain_text_untouched(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(home(tmp_path)))
    text = f"{PW} {KEY}\n{PEM} " + " ".join(FAKES) + "\n" + FAKES[1]
    raw = (line(text) + "\n" + line(json.dumps({"p": PW})) + "\n" + line(PLAIN) + "\n").encode()
    out, hits = sb.scrub(raw, sb.load()[0])
    assert len(out) == len(raw)
    first, nested, plain = [json.loads(l)["message"]["content"] for l in out.decode().splitlines()]
    for secret in [PW, KEY, "QUJDQUJD", *FAKES]:
        assert secret not in first + nested, secret[:6]
    assert plain == PLAIN
    assert sum(hits.values()) == 2 + 1 + 1 + len(FAKES) + 1


def test_cli_edits_in_place_keeps_inode_and_prints_no_value(tmp_path):
    h = home(tmp_path)
    f = h / "p" / "s.jsonl"
    f.parent.mkdir()
    f.write_text(line(f"{KEY} {FAKES[0]}") + "\n")
    os.utime(f, (1_700_000_000, 1_700_000_000))
    before = f.stat()
    env = {**os.environ, "HOME": str(h)}
    r = subprocess.run([sys.executable, str(TOOL), "--list", str(f), str(h / "vanished.output")], env=env, capture_output=True, text=True)
    after = f.stat()
    assert r.returncode == 0, r.stderr
    assert not (h / ".local/log/watchdog-failures.secret-blank").exists()   # a file that is gone is not a failure
    assert (after.st_ino, after.st_size, after.st_mtime) == (before.st_ino, before.st_size, before.st_mtime + 1)
    assert KEY not in f.read_text() and FAKES[0] not in f.read_text()
    assert KEY not in r.stdout + r.stderr and FAKES[0] not in r.stdout + r.stderr


def test_pre_backup_takes_only_files_newer_than_its_stamp(tmp_path):
    h = home(tmp_path)
    src = h / "src"
    src.mkdir()
    for name, age in (("new.jsonl", 0), ("old.jsonl", 3 * 86400)):
        (src / name).write_text(line(KEY))
        t = (src / name).stat().st_mtime - age
        os.utime(src / name, (t, t))
    (h / "list").write_text("new.jsonl\nold.jsonl\ngone.jsonl\n")
    env = {**os.environ, "HOME": str(h)}
    run = [sys.executable, str(TOOL), "--pre-backup", str(src), str(h / "list")]
    assert subprocess.run(run, env=env).returncode == 0
    assert KEY not in (src / "new.jsonl").read_text() and KEY in (src / "old.jsonl").read_text()


def test_no_secret_list_writes_a_rail_and_still_blanks_shapes(tmp_path):
    f = tmp_path / "s.jsonl"
    f.write_text(line(FAKES[0]))
    env = {**os.environ, "HOME": str(tmp_path)}
    r = subprocess.run([sys.executable, str(TOOL), str(f)], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and FAKES[0] not in f.read_text()
    assert "secret list" in (tmp_path / ".local/log/watchdog-failures.secret-blank").read_text()


def test_parser_blanks_before_anything_reaches_the_database(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(home(tmp_path)))
    f = tmp_path / "s1.jsonl"
    f.write_text(line(f"the key is {KEY} and {FAKES[5]}") + "\n")
    msg = parse_conversation(f).messages[0]
    assert KEY not in msg.content and FAKES[5] not in msg.content and msg.content.startswith("the key is XXXX")
    assert KEY in f.read_text()  # the parser reads; it does not edit the file


def test_the_other_layouts_our_secret_files_use(tmp_path, monkeypatch):
    monkeypatch.setattr(sb, "network_names", lambda: {"made-Up-net-name-77"})
    cred = tmp_path / "corpus/isaac-workspace-corpus/etc/credentials"
    cred.mkdir(parents=True)
    (cred / "sites.env").write_text("YELP_PW=made-Up-pw-000111\nGATE_AUTH=someone:made-Up-auth-222333\n"
                                    "APP_DSN=postgres://u:made-Up-dsn-444@db/x\nX_MCP_URL=https://x.example/m?key=madeUpQuery55566\n")
    (cred / "bitwarden-master.md").write_text("# Master password\n\n```\nmade-up-pass-phrase-words\nexport SESSION_X=$(vault unlock --raw --passwordenv X)\n```\nsee `lifedb-app-role.env`\n")
    (cred / "mcp-keys.md").write_text("- Sam: `Mk7madeUpStaffKey000111222`\n- host: rir-desktop-always-on\n")
    (cred / "MANIFEST.md").write_text("Tailscale API key old: kMadeUp123Id456CNTRL\n- the token job scripts/Run2.py POSTs "
                                      "apikey_01MadeUpId2345 to Phone-Agent-v2\n- repository KEY: sftp:box:/made/up/Repo1\n")
    (cred / "router.env").write_text("WIFI_PASSWORD=made-Up-net-name-77\n")
    got = set(sb.load(str(tmp_path))[0])
    assert b"made-Up-net-name-77" not in got and not any(b"unlock" in g for g in got)
    for not_a_secret in (b"kMadeUp123Id456CNTRL", b"scripts/Run2.py", b"apikey_01MadeUpId2345", b"Phone-Agent-v2",
                         b"sftp:box:/made/up/Repo1"):
        assert not_a_secret not in got, not_a_secret
    for want in ("made-Up-pw-000111", "made-Up-auth-222333", "made-Up-dsn-444", "madeUpQuery55566",
                 "made-up-pass-phrase-words", "Mk7madeUpStaffKey000111222"):
        assert want.encode() in got, want
    assert b"lifedb-app-role.env" not in got and b"rir-desktop-always-on" not in got


def test_found_at_any_alignment_long_and_short_counted_once():
    values = {b"Short-Val-12": "a", b"a-much-longer-made-up-value-99": "b", b"longer-made-up": "c"}
    for pad in range(9):
        out, hits = sb.scrub(b" " * pad + b"Short-Val-12 a-much-longer-made-up-value-99", values)
        assert out == b" " * pad + b"X" * 12 + b" " + b"X" * 30 and sum(hits.values()) == 2, pad


def test_a_big_file_is_read_in_windows_and_nothing_is_lost_at_a_seam(tmp_path, monkeypatch):
    monkeypatch.setattr(sb, "WINDOW", 256)
    values = {b"made-Up-pw-000111": "a"}
    for shift in range(0, 300, 7):
        f = tmp_path / "big.output"
        f.write_bytes((b"." * shift + b" made-Up-pw-000111 " + FAKES[0].encode() + b"\n" + PEM.encode()) * 3)
        assert sum(sb.blank_file(str(f), values).values()) == 9, shift
        out = f.read_bytes()
        assert b"made-Up" not in out and b"ya29" not in out and b"QUJD" not in out, shift


def test_big_blobs_are_searched_with_ripgrep_and_fall_back_without_it(monkeypatch):
    monkeypatch.setattr(sb, "RG_FROM", 0)
    values = {b"Short-Val-12": "a", b"Short-Val-12-and-a-longer-one-99": "b", b"Absent-Val-1": "c", b'Qu"oted.*[Val]-12': "d"}
    data = b'x Short-Val-12-and-a-longer-one-99 y Qu"oted.*[Val]-12 z\\n Short-Val-12'
    want = data.replace(b"Short-Val-12-and-a-longer-one-99", b"X" * 32).replace(b'Qu"oted.*[Val]-12', b"X" * 17)
    want = want.replace(b"Short-Val-12", b"X" * 12)
    assert b"Absent-Val-1" not in sb.may_hold(data, values)
    assert sb.scrub(data, values)[0] == want
    monkeypatch.setattr(sb, "RG", "/nonexistent/rg")
    assert sb.scrub(data, values)[0] == want


def test_ripgrep_search_takes_more_patterns_than_a_pipe_holds():
    values = {b"made-up-secret-%06d" % i: None for i in range(8000)}      # about 180 KB
    assert sb.rg_present(b"x made-up-secret-004242 y", values) == {b"made-up-secret-004242"}


def test_a_passphrase_with_spaces_in_a_note_is_a_secret_a_command_is_not(tmp_path):
    cred = tmp_path / "corpus/isaac-workspace-corpus/etc/credentials"
    cred.mkdir(parents=True)
    (cred / "vault-master.md").write_text("- **Master password:** `made up phrase words`\n- Unlock password: `vault unlock --raw`\n"
                                          "Passphrase: `another made up one`\n- the password lives: `in the blue binder`, ask first\n"
                                          "Password vault master pass: `third made up phrase`\n")
    got = set(sb.load(str(tmp_path))[0])
    assert b"made up phrase words" in got and b"another made up one" in got and b"third made up phrase" in got
    assert b"vault unlock --raw" not in got


def test_short_secrets_a_wifi_key_next_to_its_cue_and_the_password_of_a_user_password_pair(tmp_path, monkeypatch):
    monkeypatch.setattr(sb, "network_names", set)
    cred = tmp_path / "corpus/isaac-workspace-corpus/etc/credentials"
    cred.mkdir(parents=True)
    (cred / "router.md").write_text("- Wi-Fi password, all bands (router): `pumpkins`, set in May\n")
    (cred / "gate.env").write_text("GATE_AUTH=abc:Qx7kPm2w\nOTHER_AUTH=abc:password\n")
    values = sb.load(str(tmp_path))[0]
    cued = ["the wifi password is pumpkins ok", "nmcli psk\npumpkins", "Passphrase:\tpumpkins."]
    plain = ["I carved pumpkins today", "pumpkinseed wifi password", "wifi " + "." * 200 + " pumpkins",
             "pumpkins\0wifi password", "a password is just a word"]
    for text in cued:
        for data in (text.encode(), json.dumps(text).encode()):
            out, hits = sb.scrub(data, values)
            assert b"pumpkins" not in out and len(out) == len(data) and sum(hits.values()) == 1, data
    for text in plain:
        assert sb.scrub(text.encode(), values)[0] == text.encode(), text
    assert sb.scrub(b"sent with Qx7kPm2w today", values)[0] == b"sent with XXXXXXXX today"
