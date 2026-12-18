"""Prompt sentences for capture sessions.

Everyday, conversational lines so typing stays at your normal speed. They are lowercase with no
punctuation to keep the labelled keys clean; type them however you naturally would. Capitals,
punctuation and rewording are fine: labels come from the key log, never from the prompt text.
You only ever type these, so the key log never holds passwords or private messages.
"""

import random

PROMPT_SENTENCES: tuple[str, ...] = (
    # plans and logistics
    "i think we should leave around noon so we miss the traffic",
    "can you send me the notes from yesterday before the meeting starts",
    "the library closes early on fridays so i will go after lunch",
    "i will be a few minutes late but start without me if you need to",
    "let me know if you want to grab coffee after the lecture",
    "my phone is almost dead so i might not see your message right away",
    "we could split the bill evenly and sort out the rest later",
    "remind me to buy milk and bread on the way home tonight",
    "i booked the table for seven people at half past eight",
    "the bus was packed this morning so i walked the last part",
    "do you still have the charger i lent you last week",
    "i have a quick question about the assignment that is due on monday",
    "tell everyone the party starts at nine and the door will be open",
    "maybe we can study together tomorrow if you are free in the afternoon",
    "i just finished my last class and now i am heading back to the room",
    # everyday chatter
    "honestly that was the best pizza i have had in a long time",
    "i keep forgetting where i put my keys and it drives me crazy",
    "it has been raining all week and i am tired of wet shoes",
    "the new place down the street makes really good fresh bread",
    "i could not sleep last night so i watched a documentary about space",
    "everyone says the second half of the book is better than the start",
    "i tried to fix the shelf myself but now it leans a little",
    "my roommate cooked dinner and it turned out surprisingly well",
    "i love how quiet the campus gets just after sunrise",
    "we watched the whole series in one weekend and now i feel empty",
    "the coffee machine on the second floor is broken again",
    "i was going to go for a run but the wind was far too strong",
    "she told me about her trip and now i want to book a flight",
    "there is nothing better than a warm blanket on a cold evening",
    "i forgot my umbrella again so i borrowed a hat from a friend",
    "the music in that cafe was so loud we could not talk",
    # opinions and thinking out loud
    "i think the hardest part of any project is simply getting started",
    "it is strange how fast a whole term can disappear",
    "sometimes a short walk fixes a problem better than an hour of staring",
    "i would rather spend my money on experiences than on things",
    "good habits are easy to break and bad ones are somehow very sticky",
    "i read that most people overestimate what they can do in a day",
    "the trick is to write down every idea even the silly ones",
    "i have no idea why my laptop fan is so loud today",
    "people say you remember more when you write things by hand",
    "if you give me a good reason i will happily change my mind",
    # questions
    "what time does the train leave and which platform is it from",
    "have you ever tried making bread from scratch without a recipe",
    "who is bringing the speakers and who is bringing the snacks",
    "do you know a quiet spot where we could finish the report",
    "why does the wifi always drop right when i start a video call",
    "where did you get that jacket because i really like the colour",
    "how long do you think the walk to the station will take",
    "are you free this weekend or are you working on the project",
    # numbers and times, naturally
    "the lecture is in room 204 and it starts at 9 sharp",
    "i have about 40 minutes before my next class so lets get lunch",
    "we sold 120 tickets last year and this year we need at least 150",
    "the meeting moved to 3 30 on thursday in the room on floor 2",
    "my flight lands at 6 45 and the taxi will wait for 20 minutes",
    "i counted 17 steps on the staircase and 3 doors on the way up",
    "it is about 12 miles from here and the trip takes roughly 25 minutes",
    "the shop opens at 8 and the first delivery usually arrives by 10",
    "i scored 85 on the quiz which is 9 points better than last time",
    "there were 6 of us in the car and 4 bags in the back",
    "dinner is at 7 15 so be ready by 6 45 if you want a ride",
    "the batteries last around 30 hours and charge in about 2",
    "flat 12 is on the third floor and the lift only goes to 2",
    "we need 5 chairs 3 tables and 2 extension cords for the event",
    # sentences that naturally hit rare letters
    "just a quick question about the jazz night at the bakery on friday",
    "the zoo had an exhibit with a lazy jaguar and two playful zebras",
    "my boxer jumped over the fence and chased a squeaky toy across the yard",
    "she explained the experiment very quickly but i followed the whole thing",
    "the queens guard marched past the quiet square at exactly noon",
    "he quit the job to travel and sent me a postcard from the jungle",
    "a dozen quail eggs and an extra jar of jam please",
    "the wizard in the game casts a freezing spell that really annoys everyone",
    "i enjoyed the quiz but the extra questions on geography were a nightmare",
    "next week we explore a new maze and fix the broken zipper on my bag",
    "my cousin makes excellent jam and gives away jars to every neighbor",
    "this mixture of lemon juice and honey works like magic on a sore throat",
    "the jury reached a verdict quickly and everyone left the courtroom",
    "i just realized the pizza box is empty and the juice is gone too",
    "an exquisite old clock hangs above the fireplace and still keeps perfect time",
    # longer, flowing lines
    "when i was little we used to spend the whole summer by the lake and nobody ever checked the time",
    "i started the day with a long list and by the evening i had only crossed off half of it",
    "if the weather stays nice we should have the picnic by the river instead of inside",
    "the more i practice the easier it gets and the less i worry about making mistakes",
    "after dinner we sat on the balcony and talked until the streetlights came on",
    "i am trying to read more this year so i keep a book in my bag at all times",
    "the best advice i ever got was to stop waiting until i feel completely ready",
    "he walked into the room looked around slowly and then asked where the food was",
    "we got lost on the way but the detour led us to a lovely little village",
    "my grandmother always says that a good breakfast makes the whole day better",
    "i spent the afternoon sorting old photos and found some i had totally forgotten",
    "the sky turned orange for a few minutes and then all at once it was dark",
    "i cannot decide between the blue one and the green one so i might get both",
    "whenever i try a new recipe i end up changing half of the ingredients",
    "the walk home takes about the same time as the bus so i usually just walk",
    # short and punchy
    "sounds good to me",
    "give me five minutes and i will call you back",
    "no worries we can do it another time",
    "that works perfectly thank you so much",
    "see you at the usual place later",
    "i am on my way and should be there soon",
    "let me think about it and get back to you",
    "great idea lets try it tomorrow morning",
    "yes please and thanks for asking",
    "can we move it to next week instead",
    "i will take a look at it tonight",
    "just checking in to see how you are doing",
    # work and study flavoured
    "i rewrote the introduction twice and it still feels a little flat",
    "the results look promising but we need more data before we decide",
    "can you review my draft and tell me which parts are confusing",
    "i spent most of the morning fixing a tiny bug in the code",
    "the deadline got pushed back by a week which is a huge relief",
    "we agreed to meet every tuesday and share what we finished",
    "she gave a really clear presentation and answered every question",
    "the key is to keep the plan simple and stick with it for a month",
    "i am going to organize my notes by topic instead of by date",
    "the project has three parts and we have only finished the first one",
    "my new number ends in 7 8 6 3 so save it before you forget",
    "the code for the door is 9 4 7 2 and it changes every month",
    "she lives at 58 north street and the bell is on the right side",
    "the game finished 3 2 after extra time and the crowd went wild",
    "i have a 9 30 dentist appointment and then a 11 15 haircut",
    "flights 674 and 785 were both delayed by about 90 minutes",
    "order 4096 shipped on the 28th and should arrive by the 5th",
    "i saved 36 dollars on the 79 dollar jacket which feels like a win",
    "our group chat has 48 people and only 6 of them ever reply",
    "the recipe says 350 degrees for 45 minutes or until golden on top",
    "the track is 8 laps long and my best time was 4 minutes 57 seconds",
    "page 67 has the diagram and chapter 9 explains the whole method",
)

DIGIT_PROMPT_MINIMUM = 6  # every session includes several number-heavy lines


def used_prompts(sessions_directory) -> set[str]:
    """Prompts already typed in earlier sessions, read from their session.json files."""
    import json
    from pathlib import Path

    used: set[str] = set()
    for metadata_path in Path(sessions_directory).glob("*/session.json"):
        try:
            used.update(json.loads(metadata_path.read_text()).get("prompts", []))
        except (OSError, ValueError):
            continue
    return used


def prompts_for_session(prompt_count: int, session_seed: int | None = None,
                        exclude: set[str] | frozenset[str] = frozenset()) -> list[str]:
    """A random selection that avoids `exclude` (earlier sessions) until the pool runs out.

    A fresh random seed is used when none is given, so no two sessions share a prompt list.
    At least DIGIT_PROMPT_MINIMUM lines contain digits so numbers stay represented.
    """
    generator = random.Random(session_seed)
    fresh = [prompt for prompt in PROMPT_SENTENCES if prompt not in exclude]
    stale = [prompt for prompt in PROMPT_SENTENCES if prompt in exclude]
    generator.shuffle(fresh)
    generator.shuffle(stale)
    pool = fresh + stale  # unused first, reuse only when everything has been typed

    chosen = pool[:prompt_count]
    with_digits = [prompt for prompt in chosen if any(character.isdigit() for character in prompt)]
    shortfall = DIGIT_PROMPT_MINIMUM - len(with_digits)
    if shortfall > 0:
        spare = [prompt for prompt in pool[prompt_count:] if any(character.isdigit() for character in prompt)]
        without_digits = [prompt for prompt in chosen if not any(character.isdigit() for character in prompt)]
        for replacement, victim in zip(spare[:shortfall], without_digits):
            chosen[chosen.index(victim)] = replacement
    generator.shuffle(chosen)
    repeats = -(-prompt_count // len(chosen)) if chosen else 1
    return (chosen * repeats)[:prompt_count]
