#!/usr/bin/env python3
"""secret_blank: keep our own secrets out of Claude transcripts.

Two sources of truth: the VALUES in our own secret files (read at run time, never stored) and a short list of
token SHAPES. Matches are overwritten with X of the same length, in place, so JSON stays valid and a running
session keeps its place in the file. Nothing here ever prints or logs a value: counts, file paths and the NAME
of the variable only.

  secret_blank.py [--dry-run] [--list] FILE...
  secret_blank.py --pre-backup SRC LIST     files of LIST (relative to SRC) and /tmp task outputs changed since
                                            the last run (first run: 24 h); claude-sessions-backup calls this
  secret_blank.py --catch-up DAYS ROOT      everything under ROOT changed in DAYS, in 200 MB pieces

v2/parser.py calls scrub() on every transcript before a row reaches the database.
A secret list that cannot be read writes ~/.local/log/watchdog-failures.secret-blank (rail class agent).
"""

import argparse
import collections
import glob
import json
import os
import re
import stat
import subprocess
import sys
import time
import urllib.parse

MIN_LEN = 12

# ---------------------------------------------------------------- the values

# Where our secrets live, under $HOME.
SOURCES = (
    ".*-env", ".*-env.bak*",
    "corpus/isaac-workspace-corpus/etc/credentials/**/*",
    ".config/*/*env", ".config/*/token", ".config/*/*token*.json", ".config/*/credentials.json",
    ".config/*/keystore.properties",
)
TEXT_SUFFIXES = {"", ".env", ".yaml", ".yml", ".json", ".md", ".txt", ".properties"}
SECRET_WORD = re.compile(r"(key|token|secret|password|passwd|passphrase)s?$|^(pass|pwd|pw|auth|jwt)$")
# A name ending in one of these describes a secret, it is not one (ACCESS_KEY_ID, TOKEN_URI, KEY_FILE ...).
NOT_SECRET_LAST = {"id", "ids", "url", "uri", "endpoint", "path", "file", "dir", "name", "type", "method", "expiry",
                   "expires", "expiration", "at", "ttl", "length", "count", "alias", "scope", "label", "hint",
                   "fingerprint", "policy", "location", "prefix", "user", "username", "email", "host"}
NOT_SECRET_ANY = {"public", "publishable", "sitekey"}
ENV_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][\w.\-]*)\s*=\s*(.*?)\s*$")
YAML_LINE = re.compile(r"^\s*(?:-\s+)?([A-Za-z_][\w.\-]*)\s*:\s+(.*?)\s*$")
# prose: "- **API key:** `value`", "| Password | value |", "token = value"
PROSE_LINE = re.compile(r"^[\s>*\-#|]*([A-Za-z][\w .()/\-]{0,50}?)[*`]*\s*(?:[:=|])[*\s]*(`[^`]+`|\S+)")


# a secret inside something else, whatever the line is called: a password in a connection string, a key in a URL
EMBEDDED = re.compile(r"://[^/\s:@'\"]*:([^/\s@'\"`]{12,})@|[?&](?:api_?key|key|token|secret|password)=([^&\s'\"`)#]{12,})"
                      r"|\bpassword=([^\s'\"&;`]{12,})")
# a URL that is itself the credential
SECRET_URL = re.compile(r"(?i)(mcp|webhook)_url$")
# prose credential files (.md, .txt) named for what they hold
SECRET_FILE = re.compile(r"(?i)key|token|secret|passw|master|recovery|login")
# in a note not named for secrets, only a password line is mined (key and token lines carry ids and file names)
SECRET_MENTION = re.compile(r"(?i)passw|\bpin\b|recovery")
# not the secret itself: Tailscale and Anthropic key ids, ssh fingerprints, backup repository addresses
ID_FORMAT = re.compile(r"^(apikey_|SHA256:|MD5:|sftp:|rclone:|b2:|s3:)|CNTRL$")
# The two short secrets. The password of a user:password pair, when it mixes 3 kinds of character. A Wi-Fi key, which
# may be an ordinary word: taken from the note line that names it, and blanked only as a whole word beside a cue.
SHORT_MIN = 8
CUED = ":cued"
WIFI_LINE = re.compile(r"(?i)^[\s>*\-#|]*wi-?fi (?:password|passphrase|key)\b[^`]*`([^`\s]{8,63})`")
CUE = re.compile(rb"(?i)wi-?fi|\bwpa|\bpsk\b|\bssid\b|802-11|nmcli|wireless|passw|passphrase|\bpwd?\b")
CUE_REACH = 160


def char_kinds(t):
    """How many of: lower, upper, digit, symbol (not the - _ . / of names and paths)."""
    return sum(bool(re.search(c, t)) for c in (r"[a-z]", r"[A-Z]", r"\d", r"[^A-Za-z0-9\-_./:=\[\]{}]"))


def looks_random(t):
    """12+ characters mixing 3 of: lower, upper, digit, symbol (not the - _ . / of names and paths)."""
    if len(t) < MIN_LEN or t.startswith(("http", "/", "~", ".", "$")) or "://" in t or "@" in t or ID_FORMAT.search(t):
        return False
    if re.fullmatch(r"[\w.\-]+(/[\w.\-]*)+", t):      # a path
        return False
    return char_kinds(t) >= 3


def prose_values(base, text):
    """Secrets written into a note with no name in front: a code-block line, or a random-looking word."""
    named, fenced = bool(SECRET_FILE.search(base)), False
    for ln in text.splitlines():
        if ln.lstrip().startswith("```"):
            fenced = not fenced
            continue
        word = ln.strip()
        if fenced and named and len(word) >= MIN_LEN and not re.search(r"\s|^[/~$#]|://", word):
            yield word
        elif named or SECRET_MENTION.search(ln):
            for t in re.split(r"[\s`*|\"'()<>,;]+", ln):
                if looks_random(t.strip(".:")):
                    yield t.strip(".:")


def secret_name(name):
    words = [w.lower() for w in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+", name)]
    if not words or words[-1] in NOT_SECRET_LAST or NOT_SECRET_ANY & set(words):
        return False
    return any(SECRET_WORD.search(w) for w in words)


def clean(raw, spaces_ok):
    """The secret inside a right-hand side, or None when it is not one."""
    v = raw.strip()
    quoted = len(v) > 1 and v[0] == v[-1] and v[0] in "'\"`"
    if v and v[0] in "'\"`" and v[0] in v[1:]:
        v = v[1:v.index(v[0], 1)]
        quoted = True
    elif spaces_ok:
        v = re.split(r"\s+#", v)[0]
    if len(v) < MIN_LEN or v[0] in "$<{[/~(" or v.startswith(("http://", "https://")) or "..." in v or "…" in v:
        return None
    if any(c.isspace() for c in v) and not (quoted and spaces_ok):
        return None
    if ID_FORMAT.search(v) or len(set(v)) < 5 or re.fullmatch(r"[^@\s]+@[^@\s]+\.[a-z]+", v):
        return None
    return v


def _from_json(obj, out, name=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            _from_json(v, out, str(k))
    elif isinstance(obj, list):
        for v in obj:
            _from_json(v, out, name)
    elif isinstance(obj, str) and secret_name(name):
        v = clean(obj, spaces_ok=False)
        if v:
            out.append((name, v))


def values_in(path, text):
    """[(variable name, value)] found in one secret file."""
    suffix = os.path.splitext(path)[1].lower()
    base = os.path.basename(path)
    out = []
    if suffix == ".json":
        try:
            _from_json(json.loads(text), out)
            return out
        except ValueError:
            pass
    prose = suffix in (".md", ".txt")
    for m in EMBEDDED.finditer(text):
        found = m[1] or m[2] or m[3]
        if not found.startswith(("$", "<", "{")) and "..." not in found:
            out += [(base, v) for v in {found, urllib.parse.unquote(found)} if len(set(v)) >= 5]
    if prose:
        out += [(base, v) for v in prose_values(base, text)]
    lines = [ln for ln in text.splitlines() if ln.strip()]
    # a file that is nothing but the secret, named for it (…/token, …-api-token, …-password)
    if len(lines) == 1 and not re.search(r"\s|=|:\s", lines[0].strip()) and secret_name(os.path.splitext(base)[0]):
        v = clean(lines[0], spaces_ok=False)
        return out + ([(base, v)] if v else [])
    for ln in lines:
        wifi = prose and WIFI_LINE.match(ln)
        if wifi:
            out.append((CUED, wifi[1]))
        m = ENV_LINE.match(ln)
        spaces_ok = bool(m)
        if not m:
            m = (PROSE_LINE if prose else YAML_LINE).match(ln)
        if m and SECRET_URL.search(m[1]):
            url = m[2].strip("'\"")
            if re.match(r"https?://\S*(\?\S{12,}|/[A-Za-z0-9_\-]{20,})", url):
                out.append((m[1], url))
            continue
        if not m or not secret_name(m[1]):
            continue
        # a passphrase may have spaces: in prose, take it when it is in backticks on a line that names it, not a command
        phrase = prose and m[2].startswith("`") and re.search(r"(?i)passw|passphrase", m[1]) and not re.search(r" -|\$\(", m[2])
        v = clean(m[2], spaces_ok or bool(phrase))
        # in prose, a word or a chain of words is a sentence ("password: see-the-vault"), not a secret
        if v and not (prose and not m[0].lstrip().startswith("export") and re.fullmatch(r"[A-Za-z]+([\-_.'][A-Za-z]+)*[.,;]?", v)):
            out.append((m[1].strip(), v))
            pw = v.partition(":")[2] if m[1].upper().endswith("AUTH") else ""                    # user:password
            if len(pw) >= MIN_LEN or (len(pw) >= SHORT_MIN and char_kinds(pw) >= 3):
                out.append((m[1].strip(), pw))
    return out


def variants(value):
    """The ways a value shows up in a transcript: as is, inside JSON (once or twice), inside a URL."""
    forms = {value, urllib.parse.quote(value, safe=""), urllib.parse.quote_plus(value)}
    for ascii_ in (True, False):
        once = json.dumps(value, ensure_ascii=ascii_)[1:-1]
        forms |= {once, json.dumps(once, ensure_ascii=ascii_)[1:-1]}
    return {f.encode("utf-8", "surrogatepass") for f in forms if "\n" not in f}


def network_names():
    """Saved Wi-Fi names: broadcast on air, so a "password" that is one of them is not a secret."""
    try:
        r = subprocess.run(["nmcli", "-t", "-f", "NAME", "connection", "show"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return set()
    return set(r.stdout.splitlines())


def load(home=None):
    """({bytes: label}, [problems]). The label is "file:NAME"; it never holds any part of a value."""
    home = home or os.path.expanduser("~")
    values, problems, public = {}, [], network_names()
    for pattern in SOURCES:
        for path in sorted(glob.glob(os.path.join(home, pattern), recursive=True)):
            if os.path.splitext(path)[1].lower() not in TEXT_SUFFIXES and "-env" not in os.path.basename(path):
                continue
            try:
                if not os.path.isfile(path) or os.path.getsize(path) > 200_000:
                    continue
                with open(path, encoding="utf-8", errors="replace") as f:
                    found = values_in(path, f.read())
            except OSError as e:
                problems.append(f"cannot read {path} ({e.strerror})")
                continue
            prose = os.path.splitext(path)[1].lower() in (".md", ".txt")
            for name, value in found:
                if value in public:
                    continue
                label = os.path.basename(path) + (CUED if name == CUED else "" if prose else f":{name}")
                for form in variants(value):
                    values.setdefault(form, label)
    if not values:
        problems.append("no secret values found in any of the files")
    return values, problems


# ---------------------------------------------------------------- the shapes

# (kind, literal that must be present, pattern)
SHAPES = (
    ("google-access", b"ya29.", rb"ya29\.[A-Za-z0-9_\-.]{20,}"),
    ("google-refresh", b"1//0", rb"1//0[A-Za-z0-9_\-]{20,}"),
    ("google-refresh", b"1%2F%2F0", rb"1%2F%2F0[A-Za-z0-9_\-]{20,}"),
    ("google-client-secret", b"GOCSPX-", rb"GOCSPX-[A-Za-z0-9_\-]{20,}"),
    ("sk", b"sk-", rb"sk-[A-Za-z0-9_\-]{20,}"),
    ("github", b"gh", rb"gh[opsur]_[A-Za-z0-9]{30,}"),
    ("github", b"github_pat_", rb"github_pat_[A-Za-z0-9_]{40,}"),
    ("slack", b"xox", rb"xox[abprs]-[A-Za-z0-9\-]{20,}"),
)
SHAPES = tuple((kind, lit, re.compile(rx)) for kind, lit, rx in SHAPES)
# Body of a private key as it sits in a transcript: real or escaped newlines, spaces, Read's line numbers and arrow.
PEM = re.compile(rb"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----"
                 rb"((?:\\+[nrt/]|[ \t\r\n]|[A-Za-z0-9+/=]|\xe2\x86\x92)+)")
PEM_CHAR = re.compile(rb"(\\+[nrt/])|[A-Za-z0-9+/=]")
WORD = frozenset(b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-+/")


def _starts_a_token(data, at):
    """Not the tail of a longer word or of a base64 blob; a JSON \\n, \\r or \\t before it is a boundary."""
    if at == 0 or data[at - 1] not in WORD:
        return True
    return at > 1 and data[at - 2] == 0x5C and data[at - 1] in b"nrt"


RG = "rg"
RG_FROM = 4_000_000       # below this, starting a process costs more than it saves


def rg_present(data, values):
    """The forms ripgrep finds in data, or None when it cannot say. Patterns go through a file in memory, never on disk
    or in argv (a pipe blocked for 2 h 42 on 2026-12-25: past 16,384 pages of pipes per user a new one holds 4 KB)."""
    patterns = b"\n".join(sorted(values, key=len, reverse=True)) + b"\n"      # longest first: it wins at a position
    try:
        with os.fdopen(os.memfd_create("rg-patterns"), "wb") as mem:
            mem.write(patterns)
            mem.flush()
            r = subprocess.run([RG, "--no-config", "-a", "-F", "-o", "-N", "--no-filename", "-f", f"/dev/fd/{mem.fileno()}"],
                               input=data, capture_output=True, pass_fds=[mem.fileno()], timeout=300)
    except (OSError, AttributeError, subprocess.SubprocessError):       # AttributeError: a Python built without memfd
        return None
    if r.returncode not in (0, 1):
        return None
    return set(r.stdout.split(b"\n")) & values.keys()


def may_hold(data, values):
    """The forms worth searching for. One search per form is too slow for a 500 MB transcript (28 s), so: any
    occurrence of 15+ bytes covers one whole 8-byte word at a multiple of 8; only forms with such a word in data
    are searched for. Shorter forms are always searched. ripgrep, when there, answers exactly and 5x faster."""
    if values and len(data) >= RG_FROM:
        present = rg_present(data, values)
        if present is not None:
            return present
    grams, short = {}, set()
    for form in values:
        if len(form) < 15:
            short.add(form)
            continue
        for offset in range(8):
            grams.setdefault(memoryview(form[offset:offset + 8]).cast("Q")[0], set()).add(form)
    seen = set(grams).intersection(memoryview(data)[:len(data) // 8 * 8].cast("Q"))
    return short.union(*(grams[word] for word in seen))


def _cued(data, a, b):
    """data[a:b] is a whole word with a cue within CUE_REACH bytes, in the same field (database fields are NUL-joined)."""
    if data[b:b + 1].isalnum():
        return False
    if a and data[a - 1:a].isalnum() and not (a > 1 and data[a - 2] == 0x5C and data[a - 1] in b"nrt"):
        return False
    lo, hi = max(0, a - CUE_REACH), b + CUE_REACH
    lo = max(lo, data.rfind(b"\0", lo, a) + 1)
    end = data.find(b"\0", b, hi)
    return bool(CUE.search(data, lo, hi if end < 0 else end))


def spans(data, values):
    """[(start, replacement bytes, label)] for one blob; replacements have the length of what they replace."""
    found = []
    for form in may_hold(data, values):
        label, at = values[form], data.find(form)
        while at != -1:
            if label.endswith(CUED) and not _cued(data, at, at + len(form)):
                at = data.find(form, at + len(form))
                continue
            start = at
            slashes = 0
            while start > slashes and data[start - slashes - 1] == 0x5C:
                slashes += 1
            if slashes % 2:          # its first byte belongs to a JSON escape: leave that byte
                start += 1
            found.append((start, b"X" * (at + len(form) - start), f"value:{label}"))
            at = data.find(form, at + len(form))
    for kind, literal, rx in SHAPES:
        if literal not in data:
            continue
        for m in rx.finditer(data):
            if not _starts_a_token(data, m.start()):
                continue
            # a real sk- key has a long unbroken run with a digit; a kebab-case slug does not
            if kind == "sk" and not any(re.search(rb"\d", run) for run in re.findall(rb"[A-Za-z0-9]{16,}", m[0])):
                continue
            if kind == "slack" and not re.search(rb"\d", m[0]):
                continue
            found.append((m.start(), b"X" * len(m[0]), f"shape:{kind}"))
    if b"PRIVATE KEY" in data:
        for m in PEM.finditer(data):
            if re.search(rb"[A-Za-z0-9+/]{40}", m[1][:600]):
                body = PEM_CHAR.sub(lambda c: c[1] or b"X", m[1])
                found.append((m.start(1), body, "shape:private-key"))
    # one hit per stretch: drop a match that lies inside another one
    kept, end = [], 0
    for span in sorted(found, key=lambda s: (s[0], -len(s[1]), s[2])):
        if span[0] + len(span[1]) > end:
            kept.append(span)
            end = span[0] + len(span[1])
    return kept


def scrub(data, values):
    """(data with every match blanked, Counter of label -> hits). Same length in, same length out."""
    found = spans(data, values)
    hits = collections.Counter(label for _, _, label in found)
    if found:
        data = bytearray(data)
        for start, repl, _ in found:
            data[start:start + len(repl)] = repl
        data = bytes(data)
    return data, hits


WINDOW = 32_000_000     # a file is read this much at a time: a task output of several GB must not sit in memory
EDGE = 65_536           # read past the window, further than any secret is long (a private key is a few KB)
LEAD = 256              # and a little before it, for a key header or a cue (CUE_REACH) just before the seam


def file_spans(fd, size, values):
    """spans() over a file of any size: (offset, bytes there, replacement, label), each match once."""
    for base in range(0, size, WINDOW):
        lead = min(base, LEAD)
        data = os.pread(fd, min(lead + WINDOW + EDGE, size - base + lead), base - lead)
        for start, repl, label in spans(data, values):
            if lead <= start < lead + WINDOW:
                yield base - lead + start, data[start:start + len(repl)], repl, label


def blank_file(path, values, dry_run=False):
    """Blank one regular file in place. Only the matched bytes are written, so appends by a live session survive."""
    with open(path, "rb" if dry_run else "r+b") as f:
        before = os.fstat(f.fileno())
        hits = collections.Counter()
        for at, old, repl, label in file_spans(f.fileno(), before.st_size, values):
            hits[label] += 1
            # skip a span that was rewritten under us
            if not dry_run and os.pread(f.fileno(), len(repl), at) == old:
                os.pwrite(f.fileno(), repl, at)
        if hits and not dry_run and os.fstat(f.fileno()).st_size == before.st_size:
            # one second on: rsync and the ETL see a change, age-based pruning still sees the old age
            os.utime(f.fileno(), ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
    return hits


# ---------------------------------------------------------------- which files

def changed(paths, since):
    """The regular files (no links) among paths modified after since."""
    for p in paths:
        try:
            st = os.lstat(p)
        except OSError:
            continue
        if stat.S_ISREG(st.st_mode) and st.st_mtime > since:
            yield p


def task_outputs():
    """Background-task output files of every session (SECRET_BLANK_TASKS: another glob, for tests)."""
    return glob.glob(os.environ.get("SECRET_BLANK_TASKS") or f"/tmp/claude-{os.getuid()}/*/*/tasks/*")


PIECE = 200_000_000


def catch_up_files(root, since, pause):
    """One project folder at a time, resting after every PIECE bytes, so it never reads the tree in one go."""
    read = 0
    folders = sorted(glob.glob(os.path.join(root, "*")))
    for folder in folders + [None]:       # None: the task outputs, last
        paths = task_outputs() if folder is None else [os.path.join(d, f) for d, _, fs in os.walk(folder) for f in fs]
        for path in changed(paths, since):
            try:
                read += os.path.getsize(path)
            except OSError:
                continue
            yield path
            if read >= PIECE:
                time.sleep(pause)
                read = 0


def kind_of(label):
    return "value" if label.startswith("value:") else label


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*")
    ap.add_argument("--pre-backup", nargs=2, metavar=("SRC", "LIST"))
    ap.add_argument("--catch-up", nargs=2, metavar=("DAYS", "ROOT"))
    ap.add_argument("--pause", type=float, default=2.0, help="seconds of rest after each 200 MB in --catch-up")
    ap.add_argument("--dry-run", action="store_true", help="change nothing")
    ap.add_argument("--list", action="store_true", help="one line per file with matches: variable names and counts")
    args = ap.parse_args(argv)

    home = os.path.expanduser("~")
    rail = os.environ.get("SECRET_BLANK_RAIL") or os.path.join(home, ".local/log/watchdog-failures.secret-blank")
    stamp = os.path.join(home, ".local/state/secret-blank/stamp")
    try:
        os.nice(19)
    except OSError:
        pass
    began = time.time()
    values, problems = load(home)

    if args.pre_backup:
        src, listfile = args.pre_backup
        since = os.path.getmtime(stamp) if os.path.exists(stamp) else began - 86400
        with open(listfile, encoding="utf-8", errors="surrogateescape") as f:
            listed = [os.path.join(src, ln) for ln in f.read().split("\n") if ln]
        paths = changed(listed + task_outputs(), since)
    elif args.catch_up:
        paths = catch_up_files(args.catch_up[1], began - float(args.catch_up[0]) * 86400, args.pause)
    else:
        paths = args.files

    checked = failed = 0
    total, per_file = collections.Counter(), 0
    for path in paths:
        try:
            hits = blank_file(path, values, args.dry_run)
        except FileNotFoundError:      # temporary files come and go
            continue
        except OSError as e:
            failed += 1
            print(f"secret-blank: not checked ({e.strerror}): {path}")
            continue
        checked += 1
        if hits:
            per_file += 1
            total.update(hits)
            if args.list:
                print(f"{path}\t" + "\t".join(f"{label}={n}" for label, n in sorted(hits.items())))

    if failed:
        problems.append(f"{failed} file(s) could not be checked")
    kinds = collections.Counter()
    for label, n in total.items():
        kinds[kind_of(label)] += n
    verb = "would blank" if args.dry_run else "blanked"
    print(f"secret-blank {time.strftime('%Y-%m-%dT%H:%M:%S')}: {len(values)} forms of our values, {checked} files "
          f"checked, {verb} {sum(total.values())} in {per_file} files "
          f"[{', '.join(f'{k}={n}' for k, n in sorted(kinds.items())) or 'nothing'}] {time.time() - began:.1f}s")

    if args.dry_run:
        return 0
    if problems:
        os.makedirs(os.path.dirname(rail), exist_ok=True)
        with open(rail, "w", encoding="utf-8") as f:
            f.write(f"SECRET-BLANK {time.strftime('%Y-%m-%dT%H:%M:%S%z')}: the secret list or a transcript could not "
                    f"be read, so secrets may stay in the backup: {'; '.join(problems)[:400]}\n")
    elif args.pre_backup and os.path.exists(rail):
        os.remove(rail)
    if args.pre_backup and not failed:
        os.makedirs(os.path.dirname(stamp), exist_ok=True)
        with open(stamp, "w"):
            pass
        os.utime(stamp, (began, began))
    return 0


if __name__ == "__main__":
    sys.exit(main())
