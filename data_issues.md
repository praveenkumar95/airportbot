# Data issues in Airline_QA_Dataset_for_LLM_Training.xlsx

Report only: the workbook has not been changed. Each item has a proposed answer
that stands on its own, i.e. it still makes sense when shown without its question.

## A. Answers that do not fully answer their own question

| ID | Question | Problem | Proposed answer |
|---|---|---|---|
| Q001 | How can I book a flight with SkyNova Airways? | Lists *where* you can book, not *how*. | To book a SkyNova flight, search for your route and dates on our website or app, choose a fare, enter each passenger's name exactly as it appears on their passport, and pay. You can also book by calling our 24/7 contact centre or through a travel agent. Booking online or in the app gives the lowest fares and an instant e-ticket confirmation. |
| Q002 | Can I book a flight for someone else? | The last clause does not follow: "you may be asked to show the card at check-in, **so** we recommend adding the traveller as a contact". | You can book a flight for someone else. Enter the traveller's full name exactly as it appears on their passport. You can pay with your own card, but you may be asked to show that card at check-in. Add the traveller's phone number and email as contact details so they receive flight updates. |
| Q026 | Can I cancel within 24 hours of booking for free? | Starts "Yes." but the rule only covers bookings made at least 7 days before departure, so for many people the answer is "No". | Bookings made at least 7 days before departure can be cancelled free of charge within 24 hours of booking. Bookings made less than 7 days before departure follow the normal refund rules for your fare. |
| Q036 | Can children travel alone? | Does not say who *cannot* travel alone (children under 5 are implied but never stated). Please confirm the under-5 rule before using this. | Children under 5 cannot travel alone. Children aged 5 to 11 can travel alone only with our Unaccompanied Minor service, which must be booked in advance for a fee. Travellers aged 12 to 15 can travel alone and may use the service if they wish. |

## B. Answers that only make sense with their question

These start with "Yes." / "No." or refer to the question with "it". Shown on
their own (for example as a search result), they lose their meaning.

| ID | Question | Starts with | Proposed answer |
|---|---|---|---|
| Q004 | Can I hold a fare without paying immediately? | Yes. | Fare Lock holds a fare's price for up to 72 hours for a small non-refundable fee. If you complete the booking within that time, the fee is deducted from the total. |
| Q006 | Can I book a one-way ticket? | Yes. | One-way, return and multi-city bookings are all available on our website and app. |
| Q009 | What is the checked baggage allowance? | It depends... | Checked baggage allowance depends on your fare: Economy Light includes none, Economy Classic includes 23 kg, Economy Flex includes 30 kg, and Business Class includes 2 bags of 32 kg each. Your exact allowance is shown on your e-ticket. |
| Q014 | Can I carry liquids in my cabin bag? | Yes, | Liquids in your cabin bag must be in containers of 100 ml or less, all placed in one clear resealable bag of up to 1 litre. Medicines and baby food are allowed in larger amounts but may be checked at security. |
| Q015 | Can I bring sports equipment like golf clubs or a bicycle? | Yes. | Sports equipment such as golf clubs, bicycles and surfboards can be checked in and counts toward your baggage allowance. Bicycles and surfboards must be packed in a proper case. Register large items in 'Manage Booking' at least 48 hours before departure. |
| Q019 | Can I use a mobile boarding pass? | Yes. | Mobile boarding passes are accepted: after online check-in, download your boarding pass to the SkyNova app or your phone's wallet. Some airports still require a printed pass; we will tell you if this applies. |
| Q021 | Can I choose my seat? | Yes. | You can choose your seat. Seat selection is free on Economy Flex and Business fares. On other fares you can pay to choose a seat, or get one free at online check-in. |
| Q028 | Can I transfer my ticket to another person? | No. | Tickets cannot be transferred to another person: the person travelling must be the person named on the ticket. |
| Q034 | How do I request wheelchair assistance? | Request it... | Request wheelchair assistance in 'Manage Booking' or by calling us at least 48 hours before departure. Assistance is free and covers check-in, security, boarding and arrival. |
| Q035 | Can I travel while pregnant? | Yes. | Pregnant passengers can fly without documents up to 28 weeks. From 28 to 36 weeks you need a doctor's letter dated within 7 days of travel. Travel is not allowed after 36 weeks (32 weeks for twins). |
| Q039 | Can I request a special meal? | Yes. | Special meals (vegetarian, vegan, gluten-free, diabetic, halal, kosher and child meals) can be requested in 'Manage Booking' at least 24 hours before departure. |
| Q040 | Is there Wi-Fi on board? | Yes, | Wi-Fi is available on most long-haul aircraft. Messaging is free for all passengers, and full browsing packages can be bought on board. Business Class passengers get free unlimited Wi-Fi. |
| Q042 | Can I use my phone during the flight? | Yes, | You can use your phone during the flight in flight mode, and use Wi-Fi and Bluetooth once the crew says it is safe. Phone calls are not allowed on board. |
| Q043 | Is there in-flight entertainment? | Yes. | Long-haul flights have seat-back screens with films, TV shows, music and games. On short flights you can stream entertainment to your own device through the SkyNova app. |
| Q044 | Can I upgrade to Business Class? | Yes. | You can upgrade to Business Class by bidding through 'Manage Booking', buying an upgrade at check-in if seats are available, or using your SkyNova Miles. |
| Q047 | I forgot to add my membership number. Can I still get my miles? | Yes. | If you forgot to add your membership number, you can still claim the miles: submit a missing miles request in your account within 6 months of the flight, with your ticket number and boarding pass. |
| Q050 | Can I use miles to book a flight for a family member? | Yes. | You can use your miles to book flights for anyone you add as a nominee in your SkyNova Miles account, up to 5 nominees. |

Q002 and Q026 also start with "Yes." and are rewritten in section A.

## C. Entries that overlap

| IDs | Overlap | Proposed change |
|---|---|---|
| Q024 / Q026 | Both answer "can I cancel and get my money back?". Q024 never mentions the 24-hour free cancellation, so a customer can get two answers that seem to disagree. This pair caused the Q024 workbook failure before the paraphrase index. | Q024: Refunds depend on your fare. Economy Flex and Business fares are fully refundable before departure. Economy Classic is refundable minus a cancellation fee. Economy Light is non-refundable, but airport taxes can be refunded. Separately, bookings made at least 7 days before departure can be cancelled free of charge within 24 hours of booking. (Q026 as rewritten in section A.) |
| Q005 / Q009 / Q024 | Fare rules (checked bags, refunds) are repeated in three answers; any future change has to be made three times or they will contradict each other. | Q005: Economy Light includes a cabin bag only and no changes. Economy Classic adds 23 kg of checked baggage and allows changes for a fee. Economy Flex adds 30 kg of checked baggage, free changes and free seat selection, and is fully refundable before departure. (Keep the detailed rules in Q009 and Q024.) |
| Q007 / Q028 | Name correction vs. ticket transfer: "change the name on my ticket" matches both. | Q007: Contact us as soon as possible to correct a misspelled name. Corrections of up to 3 letters are free. Larger changes may require cancelling and rebooking, because a ticket cannot be moved to a different person. (Q028 as in section B.) |
| Q027 / Q033 | Missed flight vs. missed connection: "I missed my plane" matches both, but the outcomes differ (fee vs. free rebooking). | Q027: If you miss a flight for your own reasons, contact us as soon as possible. If you do not show up, the remaining flights on your booking may be cancelled. Depending on your fare, you may be able to rebook for a fee. If you missed a connection because our earlier flight was late, we rebook you free of charge. |
| Q030 / Q031 / Q033 | Hotels and meals during disruption appear in all three. | Q031: For delays over 3 hours we provide meal vouchers. If a delay or cancellation within our control means you must stay overnight, including after a missed connection, we provide hotel accommodation and transport. |
| Q017 / Q018 / Q022 | Three separate deadlines (online check-in closes 90 min, counters 60 min, gate 20 min before departure); each answer gives only one. | Q018: We recommend arriving 3 hours before international flights and 2 hours before domestic flights. Online check-in closes 90 minutes before departure, check-in counters 60 minutes before, and boarding gates 20 minutes before. |
| Q044 / Q045 / Q049 | Upgrades with miles and tier benefits are spread across three answers. | No rewrite needed beyond Q044 in section B; consider linking them in the app. |
