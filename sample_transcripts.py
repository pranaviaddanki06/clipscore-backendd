"""
Illustrative sample transcripts used to power ClipScore's demo mode.

These are original, hand-written transcripts (NOT scraped from any real
video or channel) built to resemble three content genres relevant to
WLDD's ecosystem: a founder interview (Storyboard18/podcast-style, echoing
WLDD's own media coverage), a creator/meme-style monologue (ScoopWhoop /
ratio content), and a quick-hit product review (D2C / brand-content style).
They exist purely so the pipeline has real, varied, timestamped text to
run against for the demo — they are clearly labelled as illustrative
everywhere they appear in the UI.
"""

from app.features import TranscriptSegment

# Each tuple: (start_sec, end_sec, text, audio_energy 0-1)

FOUNDER_INTERVIEW = [
    (0, 14, "So take me back to the beginning. How did this whole thing actually start?", 0.35),
    (14, 32, "Honestly, we had no idea what we were doing. Three of us, one laptop, and a hunch that attention was about to become the only currency that mattered online.", 0.4),
    (32, 48, "We pitched a brand through a random contact at a co-working space. They said yes. In year one we did a crore in revenue and it genuinely shocked us.", 0.55),
    (48, 66, "Wait, a crore? In year one? With three people and no funding?", 0.7),
    (66, 90, "Yeah. Nobody believed memes could be a business. For the first five years we were basically educating the entire industry while building it at the same time.", 0.5),
    (90, 108, "What's the biggest mistake you made early on that you'd never repeat?", 0.45),
    (108, 132, "We almost sold the company for peanuts in year two because we panicked during a slow quarter. Honestly, looking back, that would have been career suicide.", 0.65),
    (132, 150, "That's wild. What changed your mind?", 0.4),
    (150, 176, "A mentor told us something I never forgot: don't confuse a slow month with a dying business. We reinvested everything instead of pulling out profits, and that's still our playbook today.", 0.5),
    (176, 196, "So walk me through the acquisitions. Why buy a media company, then a D2C sneaker brand, then a design studio?", 0.4),
    (196, 224, "Because owning distribution is the whole game now. Brands used to rent attention from TV and influencers. The next phase is brands owning their own channels, and we wanted the infrastructure to do that ourselves first.", 0.55),
    (224, 244, "Is there a number that keeps you up at night?", 0.35),
    (244, 268, "Growth. We've gone from a hundred percent year-on-year to fifty percent, and honestly that scares me more than any single bad campaign ever could.", 0.7),
    (268, 288, "Last question — what's the one thing nobody in this industry is talking about yet that they should be?", 0.4),
    (288, 316, "AI-driven ad formats inside chat interfaces. It's going to look nothing like an Instagram ad or a Reddit post. Whoever figures out that format first owns the next five years of attention.", 0.6),
]

CREATOR_MONOLOGUE = [
    (0, 12, "Okay so nobody is going to believe what happened to me at 2am last night.", 0.65),
    (12, 30, "I ordered food, the delivery guy called me, and I swear he sang the entire order back to me like it was a wedding song.", 0.75),
    (30, 44, "I was crying laughing. Actually crying. My roommate thought something was wrong with me.", 0.6),
    (44, 62, "But here's the thing — nobody talks about how random Bangalore nights get. It's never just one weird thing, it's always three weird things stacked on top of each other.", 0.5),
    (62, 80, "Like why does the auto driver always know exactly which song to play the second you're heartbroken? Always. Every single time.", 0.55),
    (80, 96, "Anyway. Moral of the story — always answer unknown numbers after 1am. You will either get scammed or get content. There is no in-between.", 0.8),
    (96, 112, "Let's talk about something completely different for a second. Rent in this city is actually unhinged right now.", 0.45),
    (112, 130, "I saw a one-bedroom listed for the same price as a small car. A car that moves. This apartment does not move.", 0.6),
    (130, 148, "But okay, real talk for thirty seconds. If you're new here — don't sign anything without checking the water pressure first. I learned that the hard way.", 0.35),
    (148, 166, "And that's basically my entire personality now. Delivery guy serenades, rent horror stories, and unsolicited water pressure advice.", 0.7),
]

PRODUCT_REVIEW = [
    (0, 10, "I've used this for three weeks straight and I need to be honest with you about it.", 0.4),
    (10, 26, "The battery life claim is completely accurate, which almost never happens with these things. Two full days on one charge, no exaggeration.", 0.5),
    (26, 40, "But — and this is a real but — the app that comes with it is genuinely frustrating to set up.", 0.55),
    (40, 58, "It took me twenty minutes and two restarts just to pair it. For something this expensive, that's not okay.", 0.65),
    (58, 74, "Once it's paired though? Honestly one of the best pieces of tech I've bought this year. The sound quality alone justifies the price.", 0.6),
    (74, 90, "Would I actually recommend it to a friend? Yes. Would I warn them about the setup first? Also yes.", 0.5),
    (90, 106, "So here's my final verdict, broken into exactly three words: worth it, eventually.", 0.7),
]


def get_sample(name: str):
    mapping = {
        "founder-interview": (FOUNDER_INTERVIEW, "Founder Interview — \"Scaling Past the First Crore\"", "5:16"),
        "creator-monologue": (CREATOR_MONOLOGUE, "Creator Monologue — \"2am Bangalore Chaos\"", "2:46"),
        "product-review": (PRODUCT_REVIEW, "Product Review — \"Three Weeks With It\"", "1:46"),
    }
    raw, title, duration_label = mapping[name]
    segments = [TranscriptSegment(start=s, end=e, text=t, audio_energy=a) for s, e, t, a in raw]
    return segments, title, duration_label


SAMPLE_IDS = ["founder-interview", "creator-monologue", "product-review"]
