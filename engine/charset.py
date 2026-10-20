"""Character set, character classes and the free-form writing prompt."""

LOWER = "abcdefghijklmnopqrstuvwxyz"
UPPER = LOWER.upper()
DIGITS = "0123456789"
PUNCT = ".,!?'\"-:;()&@#$%+=/*_"

CHARS = list(LOWER + UPPER + DIGITS + PUNCT)

# characters whose lowercase body defines the x-height of a writer
XH_CHARS = set("acemnorsuvwxz")

# ink normally reaches below the baseline
DESCENDERS = set("gjpqy,;()/_@Q")

# ink normally sits exactly on the baseline (used for baseline snapping)
BASELINE_SITTERS = set("abcdefhiklmnorstuvwxzABCDEFGHIJKLMNOPRSTUVWXYZ0123456789.!?:")

# characters that are commonly written as two separate pen-lifts
TWO_PART = set("ij:;!?\"%=")

# relative width classes, used when aligning free-form writing to a transcript
NARROW = set("ijl.,!:;'|1tfr()")
WIDE = set("mwMW@%&")

# typographic characters that should reuse a straight-glyph
CMAP_ALIASES = {
    0x2019: "'", 0x2018: "'", 0x201C: '"', 0x201D: '"',
    0x2013: "-", 0x2014: "-", 0x2212: "-",
}

# Sentence pages: connected text, one printed line per written line (max 42 chars so that
# it fits on one line at normal handwriting size). Each page is one running piece of prose;
# page 1 alone covers every character.
SENTENCE_PAGES = [
    [
        "Dear Quinn, the big move is finally done!",
        "Jack, Zoe and I packed every box, and Eli",
        "drove the old VW van to 18 Xavier Road",
        "by 4:30 on Friday. Yes, it was hot; the",
        "fridge didn't fit through the door, so we",
        "tipped it 90 degrees & squeezed it in.",
        "Total cost: $275 + gas (about 15% under",
        "budget). Kitchen = tiny, but the view of",
        "Oak Hill is great. My new email address",
        "is jo_gray@mail.com, and the Wi-Fi code",
        "is #36*7/A. Can you come to our \"open",
        "house\" on Sunday at noon? Bring snacks,",
        "good music and an umbrella. Love from",
        "all of us, Nick, Gus and Ulla. P.S. Merci!",
    ],
    [
        "We woke up early and walked down to the",
        "harbour while the town was still quiet.",
        "A few fishing boats were coming back in,",
        "and the air smelled of salt and coffee.",
        "Maya bought warm bread at a tiny bakery,",
        "then we sat on the stone wall to watch",
        "the gulls fight over a lost crust. Later",
        "the sky turned grey, so we ducked into",
        "the museum next door. It was full of old",
        "maps, ship models and a jar of buttons",
        "that someone had found in the sand. When",
        "we came out, the rain had stopped, the",
        "streets were shining, and we took the",
        "long way home, just talking and laughing.",
    ],
]

# the pangram lines printed on v1 sheets; still needed to read those sheets back
SENTENCE_PAGES_V1 = [
    [
        "The quick brown fox jumps over",
        "the lazy dog. Pack my box with",
        "five dozen liquor jugs! How",
        "vexingly quick daft zebras jump?",
        "Sphinx of black quartz, judge",
        "my vow. Few discotheques provide",
        "jukeboxes; we promptly judged",
        "antique ivory buckles. Isn't it?",
        "A B C D E F G H I J K L M",
        "N O P Q R S T U V W X Y Z",
        "0 1 2 3 4 5 6 7 8 9",
        "Call 555-0123 or 24/7 & free!",
        "(a) 10% off + 2 = 3: \"Quote\" me",
        "@home, #1 prize $5 *star* / a_b",
    ],
    [
        "Dear Sam, thanks for the lovely",
        "gift. It arrived on Tuesday, just",
        "in time for Amy's birthday.",
        "We walked along the river, then",
        "stopped at a small cafe for tea",
        "and warm bread. The weather was",
        "perfect: bright, quiet, and calm.",
        "Tom said he would bring snacks,",
        "maps, and an extra jacket (in",
        "case it rains). See you at 7:30",
        "by the old station gate - please",
        "don't be late! Bring a pen and",
        "some paper; we will write down",
        "everything we see. Yours, Alex",
    ],
]
PROMPT_LINES = SENTENCE_PAGES[0]       # free-form mode uses the same first page
