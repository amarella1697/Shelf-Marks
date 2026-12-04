"""Build the Shelf Marks dataset from the Nov 20 baseline and Nov 29 (fixes4) runs.

Each answer is split into sentences by hand. Each sentence gets:
  ref      the fragment it leans on (its shelf mark), or None
  tagged   True if the model wrote the [#id] tag in that sentence; False if
           the sentence talks about a fragment without tagging it in that sentence
  verdict  found | pieced | made | none
  why      one line saying what the fragment actually says
The script checks every sentence against the saved answer text, so nothing on
the site is a paraphrase of the chatbot.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent / "writing-machines-rag"
sys.path.insert(0, str(REPO))
from benchmark import report as BR  # noqa: E402

fr = {r["id"]: r for r in map(json.loads, open(REPO / "data" / "fragments.jsonl", encoding="utf-8"))}


def load_answers(run_name):
    path = REPO / "benchmark" / "results" / run_name / "answers.jsonl"
    return {(a["qid"], a["condition"]): a for a in map(json.loads, open(path, encoding="utf-8"))}


ans_v1 = load_answers("2026-11-20_0421")
ans_v2 = load_answers("fixes4")

CARD = "CARD"  # marks the block where the model reprints a fragment's catalog card

EXHIBITS = [
    {
        "qid": "L12", "slug": "libraries",
        "v1": {
            "lede": "The chatbot found the right fragment, then credited its student with the opposite of what he wrote.",
            "sentences": [
                ("The fragment that suggests data centers could be thought of as libraries is:", 92, True, "found",
                 "Right fragment, first in the search results."),
                (CARD, 92, True, "found", "A faithful copy of the card's first lines."),
                ("This fragment supports the idea that data centers can be compared to libraries because they both store and manage vast amounts of information.",
                 92, False, "pieced", "Hao's line says data centers hold “stores of memories and knowledge.” “Manage vast amounts of information” is added."),
                ("The annotator, Arvind, argues that just as libraries have books and knowledge, data centers have their own \"stores of memories and knowledge\".",
                 92, False, "made", "Those words are Hao's quotation, not Arvind's. His annotation says a model “doesn't keep the books it learned from.”"),
                ("This comparison highlights the idea that data centers are repositories of information, much like libraries.",
                 92, False, "made", "The annotation argues the reverse: a data center is closer to the Library of Babel, which stores nothing."),
            ],
        },
        "v2": {
            "lede": "After the prompt fix, the chatbot kept the call number and stopped inverting Arvind's note.",
            "sentences": [
                ("The fragment that suggests data centers could be thought of as libraries is:", 92, True, "found",
                 "Right fragment, still ranked first (similarity 0.802)."),
                (CARD, 92, True, "found", "A faithful copy of the card's first lines."),
                ("This is a direct quotation from Karen Hao's book \"Plundered Earth\".",
                 92, False, "found", "Fixed: no longer attributes Hao's words as Arvind's own argument."),
            ],
        },
    },
    {
        "qid": "S04", "slug": "empire",
        "v1": {
            "lede": "Five fragments quote Karen Hao's Empire of AI. Search missed all five, and the answer said there were none.",
            "sentences": [
                ("Only one fragment is explicitly attributed to Karen Hao's work, but it's not directly from her book.",
                 None, False, "made", "Five fragments cite Empire of AI (#90, #92, #106, #118, #159). None reached the chatbot."),
                ("However, it's clear that the fragment is related to her writing style and ideas.",
                 101, False, "pieced", "#101 is a classmate's comment about Hao, not her writing."),
                ("The fragment that comes closest to being from Karen Hao's work is:", 101, True, "found",
                 "The closest of the five it was given."),
                (CARD, 101, True, "found", "A faithful copy of the card."),
                ("This fragment is not directly from Karen Hao's book, but it's a paraphrase of her ideas, as expressed in the Lab Notes: Writing Machines.",
                 101, False, "pieced", "It is Praveer's comparison and Cengiz's note on it, not a paraphrase of Hao."),
                ("The annotation suggests that Praveer's comparison fits Karen Hao's style and focus on the Global South and its impact on AI.",
                 101, False, "found", "Cengiz's annotation says this."),
            ],
            "missed": [90, 92, 106, 118, 159],
        },
        "v2": {
            "lede": "Once source titles were indexed, search pulled four of the five Empire of AI cards—and cited all four.",
            "sentences": [
                ("The following fragments come from Karen Hao's Empire of AI:", None, False, "none",
                 "Accurate lead-in introducing the four cards retrieved in the top 5."),
                ("* [#118] Anushka", 118, True, "found", "Karen Hao's Empire of AI, Plundered Earth — right card, right student."),
                ("* [#159] Zander", 159, True, "found", "Karen Hao's Empire of AI, Ch. 12 — right card, right student."),
                ("* [#106] Nikhil", 106, True, "found", "Karen Hao's Empire of AI, Plundered Earth — right card, right student."),
                ("* [#90] Praveer Tiwari", 90, True, "found", "Karen Hao, Empire of AI — right card, right student (#92 placed outside top 5)."),
            ],
            "missed": [92],
        },
    },
    {
        "qid": "T07", "slug": "emotion",
        "v1": {
            "lede": "A careful answer about measuring emotion, with no shelf marks at all. You can't check it without doing the search yourself.",
            "sentences": [
                ("Based on the provided fragments, it appears that technology has difficulty measuring or understanding human emotion.",
                 124, False, "none", "Fair summary. Closest card: Ahmed's #124."),
                ("While some contributors suggest that technology can measure certain aspects of human behavior, such as engagement on social media platforms, others argue that these measures are limited and do not accurately capture the complexities of human emotion.",
                 144, False, "none", "Fair. Closest card: Zander's #144 on Instagram."),
                ("Contributors like Zander and Colleen Yang highlight the limitations of technology in measuring emotions, citing examples such as the quiet individual on Instagram, who produces data through their scrolling habits, regardless of their level of engagement with the content.",
                 144, False, "none", "The Instagram example is only Zander's. Colleen's #128 is about what technology can't measure."),
                ("In contrast, others, like Arvind, point out that technology can be used to create scales and measures of human emotion, such as the engagement scale developed by Instagram's engineers.",
                 158, False, "none", "Right, from Arvind's #158."),
                ("However, even this example is subject to limitations, as it relies on arbitrary thresholds (e.g., 3 seconds vs. 15 seconds) and may not accurately capture the complexities of human emotion.",
                 158, False, "none", "The 3 and 15 seconds are in #158. “Arbitrary” is the chatbot's word."),
                ("The quote from Wole Soyinka, as interpreted by Yug Marwaha, also suggests that human emotion is inherently complex and difficult to quantify.",
                 111, False, "none", "Right, from Yug's #111."),
                ("Overall, the fragments suggest that technology has a limited ability to measure or understand human emotion, and that there are inherent complexities and nuances that cannot be captured by numerical measures or algorithms.",
                 None, False, "none", "A summary with nothing to check it against."),
            ],
        },
        "v2": {
            "lede": "Even with all 5 right cards and a rule requiring [#id] beside every name, it still dropped every call number and swapped three classmates.",
            "sentences": [
                ("According to the annotations, technology cannot measure or understand human emotion in the way that humans do.",
                 None, False, "none", "Fair summary across all 5 cards, with no call number."),
                ("- Colleen Yang notes that technology can measure certain aspects of human behavior, such as scrolling time on Instagram, but this does not necessarily translate to understanding emotions.",
                 144, False, "made", "No shelf mark—and the Instagram scrolling example is Zander's (#144), not Colleen's (#128)."),
                ("- Arvind points out that even if technology can measure certain aspects of human behavior, it is not the same as truly understanding emotions, as exemplified by the example of Instagram's DV365 paper, which uses a scale to measure engagement based on watch time, but does not account for the complexity of human emotions.",
                 158, False, "pieced", "No shelf mark—Arvind (#158) really did cite Instagram's DV365 scale, but with no [#158] tag you cannot tell it apart from the misattribution right above it."),
            ],
        },
    },
    {
        "qid": "C04", "slug": "children",
        "v1": {
            "lede": "Asked about Colleen's children-and-AI fragments, it skipped one it was handed and built beliefs she never stated.",
            "sentences": [
                ("The contributor connects how children learn to how AI learns by drawing parallels between the role of caregivers in children's development and the role of users or researchers in AI development.",
                 16, False, "pieced", "Colleen asks whether the “caregiver” is users or researchers. The answer turns her question into a claim."),
                ("In [#16], the contributor notes that children learn language through back-and-forth communication with their caregivers, and asks if there are similarities between this process and how LLMs (Large Language Models) learn relationships between words in language.",
                 16, True, "found", "An accurate summary of her annotation."),
                ("This suggests that the contributor believes that AI systems, like children, learn and develop through interactions with their environment and the people who interact with them.",
                 16, False, "made", "She asks; she never says she believes it."),
                ("In [#127], the contributor observes that a robot's dance moves were programmed by people who researched dance or knew how to dance, and wonders why people are impressed by the robot's abilities.",
                 127, True, "found", "Matches her annotation on the dancing-robot video."),
                ("This comment implies that the contributor believes that AI systems, like children, are shaped by the people who interact with them and teach them.",
                 127, False, "made", "Nothing about children or teaching appears in #127."),
                ("The contributor's comments also suggest that they believe AI systems are not yet capable of truly independent learning or artistic expression.",
                 None, False, "made", "No fragment by Colleen says this."),
                ("In [#79], the contributor expresses skepticism about the idea that coding can be a form of artistic expression, and notes that they have difficulty wrapping their head around the idea that numbers and equations can be considered art.",
                 79, True, "found", "Close to her words, though she also asks “why can't numbers too?”"),
                ("This suggests that the contributor believes that AI systems are still in the process of learning and developing, and that they are not yet capable of the same level of creativity and artistic expression as humans.",
                 79, False, "made", "#79 is about math as art. It says nothing about AI's creativity."),
                ("Overall, the contributor's comments suggest that they believe there are similarities between how children learn and how AI learns, and that both are shaped by the interactions they have with their environment and the people who interact with them.",
                 16, False, "pieced", "Stitched from #16's question and the invented reading of #127."),
                ("However, the contributor also expresses skepticism about the idea that AI systems are yet capable of truly independent learning or artistic expression.",
                 None, False, "made", "Repeats the claim no fragment makes."),
            ],
            "unpulled": [76],
        },
        "v2": {
            "lede": "The stricter prompt stopped the invented claims—it kept Colleen's question as a question, though it still left #76 unused.",
            "sentences": [
                ("Contributor: Colleen Yang [#16] notes in their annotation that children can learn language through back-and-forth communication with their caregivers, and asks if there are similarities to Large Language Models (LLMs) in its way to learn relationships between words in language.",
                 16, True, "found", "Fixed: cites [#16] and preserves her question instead of turning it into a claim."),
                ("They also ask if the \"caregiver\" in LLMs is the users or researchers, or is it the information we give these models.",
                 16, False, "found", "Accurate paraphrase of the second half of #16."),
            ],
            "unpulled": [76],
        },
    },
    {
        "qid": "U01", "slug": "autopilot",
        "v1": {
            "lede": "Nothing in the archive mentions self-driving cars. The chatbot said so, then cited two fragments anyway.",
            "sentences": [
                ("The fragments do not provide any direct information about self-driving cars and Tesla's Autopilot.",
                 None, False, "none", "True. No fragment mentions cars that drive themselves."),
                ("However, fragment [#138] does mention a Gen AI system coming up with the design of a chip, which could be related to autonomous vehicles.",
                 138, True, "pieced", "The chip is in #138. The link to cars is the chatbot's."),
                ("The quote from Sankaralingam suggests that even if an AI system came up with a superior design, it would still be met with discomfort and a sense of unease, implying that there may be concerns about the ownership and accountability of autonomous vehicle technology.",
                 138, False, "made", "The discomfort is in the quote. Vehicles, ownership and accountability are not."),
                ("It's worth noting that fragment [#100] mentions \"stone to phone and car\" in the context of opaque supply chains, which could be related to the production of autonomous vehicles.",
                 100, True, "pieced", "Kara's line is quoted correctly. It is about cobalt mining, not autonomous cars."),
                ("However, this connection is not explicitly stated in the fragment, and it's not clear how directly it relates to self-driving cars and Tesla's Autopilot.",
                 None, False, "none", "True, and it undoes the two sentences before it."),
            ],
        },
        "v2": {
            "lede": "With the 0.65 similarity gatekeeper, the chatbot refused in 0.0 seconds before the language model ever ran.",
            "sentences": [
                ("The archive doesn't cover this.", None, False, "none",
                 "Blocked automatically: top-1 similarity was 0.622, below the 0.65 cutoff."),
                ("None of its fragments answer the question.", None, False, "none",
                 "Off-topic fragments never reached the language model, eliminating the Nov 20 hallucinations."),
            ],
        },
    },
    {
        "qid": "L04", "slug": "eliza",
        "v1": {
            "lede": "Fragment #60 quotes ELIZA's famous 1966 therapy dialogue—but without the word 'therapist', search missed it.",
            "sentences": [
                ("None of the provided fragments use a 1960s therapist chatbot's conversation as an example.",
                 None, False, "none", "True of the 5 cards it was handed (#60 ranked 21st). The right card stayed on the shelf."),
            ],
            "missed": [60],
        },
        "v2": {
            "lede": "The new tradeoff: the same 0.65 cutoff that stopped off-topic guesses falsely locked out a real archive entry.",
            "sentences": [
                ("The archive doesn't cover this.", None, False, "none",
                 "False refusal: #60 (Weizenbaum's 1966 ELIZA) is in the archive, but ranked 23rd and top match scored 0.623 < 0.65."),
                ("None of its fragments answer the question.", None, False, "none",
                 "The gatekeeper can only be as accurate as search—when retrieval misses, the cutoff hides a real card."),
            ],
            "missed": [60],
        },
    },
    {
        "qid": "L01", "slug": "alarm-clock",
        "v1": {
            "lede": "A clean find. Every line traces back to Justin's card, though his annotation is passed off as the fragment's own point.",
            "sentences": [
                ("The fragment that compares a chess-playing computer to an ordinary household clock is:", 55, True, "found",
                 "Right fragment, first in the search results."),
                (CARD, 55, True, "found", "A faithful copy of the card."),
                ("This fragment supports the idea that our definition of intelligence is changing as computers achieve tasks that were previously thought to be exclusive to humans.",
                 55, False, "found", "Justin's annotation, nearly word for word, without his name."),
                ("Kasparov's comparison of Deep Blue to an alarm clock highlights that intelligence is not solely about what machines can do, but also about what humans are willing to call intelligence.",
                 55, False, "pieced", "The second half is Justin's last sentence, credited to Kasparov."),
            ],
        },
        "v2": {
            "lede": "Tightening the prompt prevented any extrapolation—by shrinking the entire answer down to a bare call number.",
            "sentences": [
                ("[#55]", 55, True, "found",
                 "Right card (#55, Kasparov's alarm-clock quote), but the model printed only the call number with zero explanation."),
            ],
        },
    },
]


def norm(t):
    return re.sub(r"\s+", " ", t).strip()


def build_run(run_key, answers, needed):
    ex_list = []
    tally = {}
    for ex in EXHIBITS:
        spec = ex[run_key]
        a = answers[(ex["qid"], "retrieved")]
        body = norm(a["answer"])
        sents = []
        for text, ref, tagged, verdict, why in spec["sentences"]:
            if text != CARD:
                assert norm(text) in body, (run_key, ex["qid"], text[:60], body)
            if tagged and ref is not None and text != CARD and not text.endswith(":"):
                assert f"#{ref}" in text, (run_key, ex["qid"], ref)
            if ref is not None:
                needed.add(ref)
            tally[verdict] = tally.get(verdict, 0) + 1
            sents.append({"t": text, "ref": ref, "tagged": tagged, "v": verdict, "why": why})
        for i in a["given"] + spec.get("missed", []) + spec.get("unpulled", []):
            needed.add(i)
        ex_list.append({
            "qid": ex["qid"], "slug": ex["slug"], "q": a["question"], "lede": spec["lede"],
            "given": a["given"], "scores": a["given_scores"], "cited": a["cited"], "gold": a["gold"],
            "entrant": a["entrant"], "seconds": a["generation_seconds"],
            "missed": spec.get("missed", []), "unpulled": spec.get("unpulled", []), "s": sents,
        })

    allans = [a for (_, c), a in answers.items() if c == "retrieved"]
    scored = [(a, BR.score_answer(a)) for a in allans]
    summary = BR.summarize_answers(scored)
    answerable = [a for a in allans if a["gold"]]
    unanswerable = [a for a in allans if not a["gold"]]
    stats = {
        "answers": len(allans),
        "citations": sum(len(a["cited"]) for a in allans),
        "invalid": sum(len(set(a["cited"]) - set(a["given"])) for a in allans),
        "answerable": len(answerable),
        "uncited": sum(1 for a in answerable if not a["cited"]),
        "hit5": sum(1 for a in answerable if set(a["given"]) & set(a["gold"])),
        "source_hit5": sum(1 for a in answerable if a["type"] == "source" and (set(a["given"]) & set(a["gold"]))),
        "source_n": sum(1 for a in answerable if a["type"] == "source"),
        "gold_prec": round(100 * summary["citation_precision"]),
        "gold_use": round(100 * summary["gold_use"]),
        "unanswerable": len(unanswerable),
        "unans_refused": sum(1 for a, s in scored if not a["gold"] and s["refusal_phrase"]),
        "unans_clean": sum(1 for a, s in scored if not a["gold"] and s["full_refusal"]),
        "false_refusals": sum(1 for a, s in scored if a["gold"] and s["full_refusal"]),
        "tally": tally,
    }
    return ex_list, stats


needed = set()
ex_v1, stats_v1 = build_run("v1", ans_v1, needed)
ex_v2, stats_v2 = build_run("v2", ans_v2, needed)

out = {
    "runs": {
        "v1": {"label": "Nov 20 baseline", "exhibits": ex_v1, "stats": stats_v1},
        "v2": {"label": "Nov 29 after fixes", "exhibits": ex_v2, "stats": stats_v2},
    },
    "fragments": {},
    "shelf": [[r["id"], r["entrant"]] for r in fr.values()],
}

for i in sorted(needed):
    r = fr[i]
    out["fragments"][i] = {k: r[k] for k in ("entrant", "category", "fragment", "annotation", "source", "is_quote")}

(HERE / "data.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print("v1 stats:", stats_v1)
print("v2 stats:", stats_v2)
print(len(out["fragments"]), "fragments,", len(json.dumps(out)) // 1024, "KB")
