"""Held-out test questions: REPORT ONLY.

Never tune thresholds, margins, synonyms, paraphrases or anything else against
this set. test_questions.py reports its accuracy; nothing else may read it.

Written before any of the retrieval changes (index paraphrases, BM25, reranker),
in varied styles: short queries, typos and casual wording. Where two rows answer
a question equally well, both IDs are accepted.
"""

HELDOUT: list[tuple[str, tuple[str, ...]]] = [
    ("book tickt online", ("Q001",)),
    ("can i pay for my moms flight with my card", ("Q002",)),
    ("havent got my confirmation email after paying", ("Q003",)),
    ("price freeze option?", ("Q004",)),
    ("whats included in economy light", ("Q005",)),
    ("typo in passenger name", ("Q007",)),
    ("cabin bag size limit", ("Q008",)),
    ("free checked bags on economy classic?", ("Q009", "Q005")),
    ("excess baggage charges", ("Q011",)),
    ("baggage missing after landing", ("Q012",)),
    ("suitcase handle broken, compensation?", ("Q013",)),
    ("golf clubs", ("Q015",)),
    ("can i pack a power bank in checked bag", ("Q016",)),
    ("web checkin timing", ("Q017",)),
    ("how long before domestic flight should i reach airport", ("Q018",)),
    ("do I need a visa or pasport to check in", ("Q020",)),
    ("seat selection cost", ("Q021",)),
    ("change travel date", ("Q023",)),
    ("refund if i cancel economy classic", ("Q024",)),
    ("cancel ticket same day i booked", ("Q026",)),
    ("i was a no show", ("Q027",)),
    ("give my ticket to my brother", ("Q028",)),
    ("flight got cancelled what can i do", ("Q030",)),
    ("delay compensation claim", ("Q032",)),
    ("missed connection due to late first flight", ("Q033",)),
    ("assistance for elderly passenger who cant walk far", ("Q034",)),
    ("flying at 30 weeks pregnant", ("Q035",)),
    ("lap infant fare", ("Q037",)),
    ("can my cat fly in cabin", ("Q038",)),
    ("halal meal request", ("Q039",)),
    ("wifi price onboard", ("Q040",)),
    ("free snacks on short flight?", ("Q041",)),
    ("phone calls allowed during flight?", ("Q042",)),
    ("can i watch tv on the plane", ("Q043",)),
    ("pay to sit in business", ("Q044",)),
    ("loyalty programme benefits", ("Q045", "Q049")),
    ("create miles account", ("Q046",)),
    ("claim missing miles", ("Q047",)),
    ("miles validity period", ("Q048",)),
    ("redeem miles for my sister", ("Q050",)),
]
