import pytest

from streamscreen.pii import PIIMatcher

M = PIIMatcher(denylist=["Jane Placeholder", "123 Example Street", "zorbtown"])

SENSITIVE = [
    "contact me at jane.doe@gmail.com",
    "jane.doe @ gmail . com",             # OCR-spaced
    "typing jane.doe@gm",                 # half-typed
    "streamer@desktop-pc:~$ ls",          # shell prompt user@host
    "call +92 300 1234567",
    "(555) 123-4567",
    "0300-1234567",
    "server 203.0.113.42 is up",
    "fe80::1ff:fe23:4567:890a",
    "aa:bb:cc:dd:ee:ff",
    "card 4111 1111 1111 1111",
    "GB82 WEST 1234 5698 7654 32",
    "SSN 123-45-6789",
    "CNIC 35202-1234567-1",
    "OPENAI_API_KEY=sk-proj-abcdefghijklmnop1234",
    "ghp_aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456789",
    "password: hunter2",
    "stream key = live_123456_abcdef",
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.sig",
    "221B Baker Street, London",
    "House No 12, Block C",
    "0x52908400098527886E0F7030069857D2E4169EE7",
    "33.6844, 73.0479",
    "Hi, I'm Jane Placeholder",
    "JANE PLACEH0LDER",                    # OCR 0/O confusion -> fuzzy
    "JanePlaceholder",                     # OCR dropped the space
    "I live at 123 Example",               # typed prefix of denylist term
    "zorbtown",
    "aZ9kQ2mN8pL4xR7tV1wY6bC3dF5gH0jK",   # high-entropy secret
]

SAFE = [
    "def analyze(self, frame):",
    "Firefox Web Browser",
    "01:46",
    "version 1.2.3",
    "git commit 3f2a9c1e8b7d6a5f4e3d2c1b0a9f8e7d6c5b4a39",
    "Loading 45%",
    "Jane",                                 # first name alone is not the full term
    "1920x1080 60Hz",
    "@everyone hello",
]


@pytest.mark.parametrize("t", SENSITIVE)
def test_sensitive(t):
    assert M.reasons(t), t


@pytest.mark.parametrize("t", SAFE)
def test_safe(t):
    assert not M.reasons(t), (t, M.reasons(t))


def test_unknown_detector():
    with pytest.raises(ValueError):
        PIIMatcher(detectors=["nope"])


def test_urdu_denylist_tolerates_arabic_letter_forms():
    m = PIIMatcher(denylist=["محمد علی", "کراچی"])
    assert m.reasons("محمد على")      # Arabic alef maksura for Urdu yeh
    assert m.reasons("كراچی")          # Arabic kaf for Urdu kaf
    assert not m.reasons("لاہور")
