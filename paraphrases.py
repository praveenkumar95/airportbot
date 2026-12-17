"""Test questions for search quality.

PARAPHRASES: reworded questions, written the way customers ask, with the
expected row ID. They deliberately avoid copying the wording of the Excel
questions, so they measure how well search handles real questions. Some have a
second acceptable ID where two rows answer the question equally well.

OFF_TOPIC: questions the airline data cannot answer; they should score below
THRESHOLD so the app says "Sorry".
"""

OFF_TOPIC: list[str] = [
    "How do I open a bank account?",
    "What is the interest rate on my savings account?",
    "I want to withdraw my salary",
    "What is the weather in Paris?",
    "Who won the football match?",
    "How do I reset my email password?",
]

PARAPHRASES: list[tuple[str, tuple[str, ...]]] = [
    ("how to book ticket?", ("Q001", "Q006")),
    ("where can I buy a plane ticket", ("Q001",)),
    ("can I book a ticket for my friend", ("Q002",)),
    ("how do I get my booking confirmation", ("Q003",)),
    ("can I reserve a fare and pay later", ("Q004",)),
    ("what do the economy fare types include", ("Q005",)),
    ("can I buy a single journey ticket", ("Q006",)),
    ("the spelling of my name is wrong on my booking", ("Q007",)),
    ("how big can my hand luggage be", ("Q008",)),
    ("how many kg of checked luggage do I get", ("Q009",)),
    ("add another suitcase to my trip", ("Q010",)),
    ("my suitcase is too heavy", ("Q011",)),
    ("my luggage is lost", ("Q012",)),
    ("my suitcase was broken on the flight", ("Q013",)),
    ("can I take shampoo in my hand luggage", ("Q014",)),
    ("can I take my bike on the plane", ("Q015",)),
    ("what am I not allowed to pack", ("Q016",)),
    ("when can I check in online", ("Q017",)),
    ("how early should I get to the airport", ("Q018",)),
    ("can I show my boarding pass on my phone", ("Q019",)),
    ("what ID do I need to check in", ("Q020",)),
    ("can I pick where I sit", ("Q021",)),
    ("what time does the gate close", ("Q022",)),
    ("I want to move my flight to another day", ("Q023",)),
    ("how do I get my money back if I cancel", ("Q024",)),
    ("when will I receive my refund", ("Q025",)),
    ("is there a free cancellation period", ("Q026",)),
    ("I missed my plane, what now", ("Q027",)),
    ("can someone else use my ticket", ("Q028",)),
    ("will you tell me if my flight is late", ("Q029",)),
    ("the airline cancelled my flight", ("Q030",)),
    ("do I get a hotel if my flight is delayed overnight", ("Q031",)),
    ("can I claim money for a late flight", ("Q032",)),
    ("my first flight is late and I will miss my connection", ("Q033",)),
    ("I need a wheelchair at the airport", ("Q034",)),
    ("can I fly when I am pregnant", ("Q035",)),
    ("can my 12 year old fly on their own", ("Q036",)),
    ("does my baby need a seat", ("Q037",)),
    ("can I travel with my dog", ("Q038",)),
    ("do you have vegetarian food", ("Q039",)),
    ("is there internet on the plane", ("Q040",)),
    ("is food free on the flight", ("Q041",)),
    ("can I use my mobile on board", ("Q042",)),
    ("are there movies on the flight", ("Q043",)),
    ("how do I get a business class upgrade", ("Q044",)),
    ("what is your frequent flyer program", ("Q045",)),
    ("how do I sign up for miles", ("Q046",)),
    ("I did not get miles for my last flight", ("Q047",)),
    ("will my points expire", ("Q048",)),
    ("what are the gold and silver levels", ("Q049",)),
    ("can I use my miles to buy a ticket for my wife", ("Q050",)),
]
